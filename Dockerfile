# Stage 1: Builder & Downloader
FROM python:3.9-slim AS builder

WORKDIR /build

# Install basic tools for downloading weights
RUN apt-get update && apt-get install -y wget && rm -rf /var/lib/apt/lists/*

# Create directory for weights
RUN mkdir -p /weights

# Download Real-ESRGAN weights (pre-cache)
RUN wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -O /weights/RealESRGAN_x4plus.pth
RUN wget https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth -O /weights/SwinIR-M_x4.pth

# Stage 2: Runtime
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies for OpenCV and others
# libgl1-mesa-glx is deprecated/missing in newer Debian (Trixie/Bookworm), use libgl1
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*

# Copy weights from builder
COPY --from=builder /weights /weights

# Copy requirements first to leverage cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY ./app /app/app

# Set PYTHONPATH
ENV PYTHONPATH=/app

# Default command (overridden in docker-compose)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

