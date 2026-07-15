from ultralytics import YOLO
import time

model_pt = YOLO('models/best.pt')
model_onnx = YOLO('models/best.onnx', task='detect')  # eksplisit set task

image_path = 'data/test_parking.jpg'
n_runs = 20
n_warmup = 5  # lebih banyak warm-up run

print("Warming up...")
for _ in range(n_warmup):
    model_pt(image_path, verbose=False)
    model_onnx(image_path, verbose=False)

start = time.time()
for _ in range(n_runs):
    model_pt(image_path, verbose=False)
pt_time = (time.time() - start) / n_runs * 1000

start = time.time()
for _ in range(n_runs):
    model_onnx(image_path, verbose=False)
onnx_time = (time.time() - start) / n_runs * 1000

print(f"\n=== HASIL BENCHMARK V2 ({n_runs}x run, {n_warmup}x warmup) ===")
print(f"PyTorch (.pt)  : {pt_time:.2f} ms")
print(f"ONNX (.onnx)   : {onnx_time:.2f} ms")
print(f"Speedup        : {pt_time/onnx_time:.2f}x")
