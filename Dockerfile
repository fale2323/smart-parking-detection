# Base image: Python 3.10 versi slim (lebih ringan dari image Python biasa)
FROM python:3.10-slim

# Set direktori kerja di dalam container
WORKDIR /app

# Install dependency sistem yang dibutuhkan OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements.txt dulu (teknik caching layer Docker)
COPY requirements.txt .

# Install PyTorch CPU-only secara eksplisit
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install sisa library dari requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy seluruh kode proyek ke dalam container
COPY . .

# Expose port 8000 (port yang dipakai API)
EXPOSE 8000

# Command untuk menjalankan API saat container start
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
