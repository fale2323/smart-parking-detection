from ultralytics import YOLO

# Load model hasil training kita sendiri
model = YOLO('models/best.pt')

# Jalankan prediksi pada gambar
results = model('data/test_parking.jpg', save=True, project='outputs', name='test1')

# Tampilkan info hasil deteksi
for r in results:
    print(f"Jumlah objek terdeteksi: {len(r.boxes)}")
    for box in r.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])
        print(f"  - {class_name}: {confidence:.2%} confidence")
