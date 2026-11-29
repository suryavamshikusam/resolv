FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HOST=0.0.0.0

WORKDIR /app

# Install CPU-only PyTorch first to keep the image small and fast to build
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

# Install remaining runtime dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, UI, diagrams, Set5 sample photos, and trained weights
COPY app.py model.py inference.py pipeline.py upscale.py utils.py ./
COPY web/ ./web/
COPY assets/ ./assets/
COPY data/set5_val/ ./data/set5_val/
COPY checkpoints/srcnn_real_x3.pth checkpoints/srgan_real_x3.pth ./checkpoints/

EXPOSE 7860

CMD ["python", "app.py", "--host", "0.0.0.0", "--port", "7860"]
