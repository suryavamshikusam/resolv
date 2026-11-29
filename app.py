"""
Neural Super-Resolution Studio: local server (Bicubic vs SRCNN vs SRGAN, 3x, Apple Silicon `mps`).

Endpoints
    GET  /                          the single-page app (web/index.html)
    GET  /assets/<file>             architecture diagrams
    GET  /api/info                  device, available models, Set5 sample names
    POST /api/upscale               raw image bytes (or ?sample=name) -> job with 4 result images
    GET  /api/result/<job>/<m>.png  one result image (original | bicubic | srcnn | srgan)
    GET  /api/pipeline/<job>        real intermediate activations for the "how it works" page

Images are decoded with EXIF orientation applied, so phone photos are never rotated.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch
from PIL import Image, ImageOps

from inference import upscale_all
from pipeline import build_pipeline
from upscale import load_trained_model
from utils import get_device

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
ASSETS_DIR = PROJECT_ROOT / "assets"
SAMPLE_DIR = PROJECT_ROOT / "data" / "set5_val"
SCALE = 3
MAX_LR_SIDE = 800  # photos larger than this are resized first, so a 3x output stays <= 2400 px
MAX_JOBS = 6

_png_pool = ThreadPoolExecutor(max_workers=4)
_infer_lock = threading.Lock()  # one GPU job at a time


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class Registry:
    """Loads SRCNN + SRGAN once, and hot-reloads them if a checkpoint changes on disk."""

    SPECS = {
        "srcnn": PROJECT_ROOT / "checkpoints" / "srcnn_real_x3.pth",
        "srgan": PROJECT_ROOT / "checkpoints" / "srgan_real_x3.pth",
    }

    def __init__(self) -> None:
        self.device = get_device()
        self.models: dict[str, torch.nn.Module] = {}
        self.meta: dict[str, dict] = {}
        self._mtimes: dict[str, float] = {}
        self.refresh()

    def refresh(self) -> None:
        for key, path in self.SPECS.items():
            if not path.exists() or self._mtimes.get(key) == path.stat().st_mtime:
                continue
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
            model, _, arch = load_trained_model(path, self.device)
            ch = 3 if arch == "srgan" else 1
            with torch.no_grad():
                model(torch.zeros((1, ch, 32, 32), device=self.device))  # warm up kernels
            self.models[key] = model
            self.meta[key] = {
                "params": sum(p.numel() for p in model.parameters()),
                "psnr": round(float(ckpt["psnr"]), 2) if isinstance(ckpt, dict) and ckpt.get("psnr") else None,
            }
            self._mtimes[key] = path.stat().st_mtime
            print(f"  ✓ {key.upper()} ready ({self.meta[key]['params']:,} params) on {self.device}")


REG: Registry | None = None
JOBS: "OrderedDict[str, dict]" = OrderedDict()


def load_image(raw: bytes | None, sample: str | None) -> tuple[Image.Image, str]:
    if sample:
        path = SAMPLE_DIR / f"{Path(sample).name}.png"
        if not path.exists():
            raise FileNotFoundError(f"Unknown sample '{sample}'.")
        img, name = Image.open(path), path.name
    else:
        if not raw:
            raise ValueError("No image received.")
        img, name = Image.open(io.BytesIO(raw)), "upload"
    img = ImageOps.exif_transpose(img)  # <- fixes sideways / upside-down phone photos
    return img.convert("RGB"), name


def prepare(img: Image.Image) -> tuple[Image.Image, bool]:
    """Return `(lr_image, was_resized)` capped so the 3x output stays <= 2400 px."""
    resized = False
    if max(img.size) > MAX_LR_SIDE:
        r = MAX_LR_SIDE / float(max(img.size))
        img = img.resize((max(16, round(img.width * r)), max(16, round(img.height * r))), Image.Resampling.LANCZOS)
        resized = True
    return img, resized


def run_job(img: Image.Image, source: str) -> dict:
    assert REG is not None
    lr, resized = prepare(img)
    with _infer_lock:
        results = upscale_all(REG.models, lr, SCALE, REG.device)

    encoded = {k: _png_pool.submit(png_bytes, v["img"]) for k, v in results.items()}
    payload_results: dict[str, dict] = {}

    job_id = uuid.uuid4().hex[:12]
    stored = {"lr": lr, "png": {k: f.result() for k, f in encoded.items()}, "pipeline": None, "source": source}
    for name, r in results.items():
        payload_results[name] = {"url": f"/api/result/{job_id}/{name}.png", "ms": round(r["ms"], 1)}

    JOBS[job_id] = stored
    while len(JOBS) > MAX_JOBS:
        JOBS.popitem(last=False)

    out_w, out_h = results["bicubic"]["img"].size
    return {
        "jobId": job_id,
        "source": source,
        "resized": resized,
        "inputSize": [lr.width, lr.height],
        "outputSize": [out_w, out_h],
        "results": payload_results,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # noqa: ANN002
        print(f"[studio] {fmt % args}")

    def _json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, data: bytes, mime: str, cache: str = "no-cache") -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        assert REG is not None
        REG.refresh()
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            self._bytes((WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8", "no-store")
            return

        if path.startswith("/assets/"):
            f = ASSETS_DIR / Path(path).name
            if not f.exists():
                self._json({"error": "Not found"}, 404)
                return
            self._bytes(f.read_bytes(), "image/svg+xml" if f.suffix == ".svg" else "image/png")
            return

        if path == "/api/info":
            samples = sorted(p.stem for p in SAMPLE_DIR.glob("*.png")) if SAMPLE_DIR.exists() else []
            self._json({
                "device": str(REG.device),
                "models": {k: REG.meta[k] for k in REG.meta},
                "samples": samples,
                "maxSide": MAX_LR_SIDE,
            })
            return

        parts = path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "result"]:
            job = JOBS.get(parts[2])
            name = parts[3].removesuffix(".png")
            if not job or name not in job["png"]:
                self._json({"error": "Result expired. Upload again."}, 404)
                return
            self._bytes(job["png"][name], "image/png", "private, max-age=3600")
            return

        if len(parts) == 3 and parts[:2] == ["api", "pipeline"]:
            job = JOBS.get(parts[2])
            if not job:
                self._json({"error": "Photo expired. Upload again."}, 404)
                return
            try:
                if job["pipeline"] is None:
                    with _infer_lock:
                        job["pipeline"] = build_pipeline(job["lr"], REG.models, REG.device)
                self._json(job["pipeline"])
            except Exception as err:  # noqa: BLE001
                self._json({"error": str(err)}, 500)
            return

        self._json({"error": "Not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        assert REG is not None
        REG.refresh()
        url = urlparse(self.path)
        if url.path != "/api/upscale":
            self._json({"error": "Not found"}, 404)
            return
        try:
            qs = parse_qs(url.query)
            sample = qs.get("sample", [None])[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else None
            img, source = load_image(raw, sample)
            self._json(run_job(img, sample or source))
        except Exception as err:  # noqa: BLE001
            self._json({"error": str(err)}, 400)


def main() -> None:
    global REG  # noqa: PLW0603
    parser = argparse.ArgumentParser(description="Resolv — 3x Super-Resolution Studio")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = parser.parse_args()

    print("Loading models...")
    REG = Registry()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"\nResolv running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
