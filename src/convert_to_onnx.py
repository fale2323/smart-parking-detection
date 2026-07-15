from ultralytics import YOLO

# Load model PyTorch yang sudah kita training
model = YOLO('models/best.pt')

# Export ke format ONNX
model.export(format='onnx', imgsz=640)

print("Konversi selesai! Cek folder models/ untuk file .onnx")
