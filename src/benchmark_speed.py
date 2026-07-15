from ultralytics import YOLO
import time

# Load kedua model
model_pt = YOLO('models/best.pt')
model_onnx = YOLO('models/best.onnx')

image_path = 'data/test_parking.jpg'
n_runs = 20  # jalankan 20 kali biar hasilnya stabil, bukan kebetulan sekali coba

# Warm-up run (biar model "siap", hasil run pertama biasanya lebih lambat karena loading)
model_pt(image_path, verbose=False)
model_onnx(image_path, verbose=False)

# Benchmark PyTorch (.pt)
start = time.time()
for _ in range(n_runs):
    model_pt(image_path, verbose=False)
pt_time = (time.time() - start) / n_runs * 1000  # rata-rata dalam ms

# Benchmark ONNX
start = time.time()
for _ in range(n_runs):
    model_onnx(image_path, verbose=False)
onnx_time = (time.time() - start) / n_runs * 1000

print(f"\n=== HASIL BENCHMARK ({n_runs}x run, rata-rata) ===")
print(f"PyTorch (.pt)  : {pt_time:.2f} ms")
print(f"ONNX (.onnx)   : {onnx_time:.2f} ms")
print(f"Speedup        : {pt_time/onnx_time:.2f}x lebih cepat")
