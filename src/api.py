from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI(title="Smart Parking Detection API")

# Load model sekali saat API pertama kali start (bukan setiap request, biar efisien)
model = YOLO('models/best.pt')

@app.get("/")
def read_root():
    return {"message": "Smart Parking Detection API is running!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Baca gambar yang diupload
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    # Jalankan deteksi
    results = model(image, verbose=False)

    # Susun hasil jadi format JSON yang rapi
    detections = []
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            detections.append({
                "class": class_name,
                "confidence": round(confidence, 4)
            })

    return {
        "filename": file.filename,
        "total_detections": len(detections),
        "detections": detections
    }
