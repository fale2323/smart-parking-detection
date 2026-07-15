import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Konfigurasi halaman
st.set_page_config(page_title="Smart Parking Detection", page_icon="🚗", layout="centered")

# Load model (Streamlit akan cache ini biar tidak reload tiap interaksi)
@st.cache_resource
def load_model():
    return YOLO('models/best.pt')

model = load_model()

# Judul dan deskripsi
st.title("🚗 Smart Parking Detection")
st.write("Upload gambar area parkir untuk mendeteksi mobil dan slot kosong.")

# Widget upload gambar
uploaded_file = st.file_uploader("Pilih gambar...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Baca gambar yang diupload
    image = Image.open(uploaded_file)
    
    # Tampilkan gambar asli
    st.subheader("Gambar Asli")
    st.image(image, use_container_width=True)
    
    # Jalankan deteksi
    with st.spinner("Mendeteksi objek..."):
        results = model(image, verbose=False)
    
    # Tampilkan gambar hasil (dengan bounding box)
    result_image = results[0].plot()  # ini otomatis gambar bounding box + label
    result_image = result_image[:, :, ::-1]  # convert BGR ke RGB (OpenCV vs PIL beda urutan warna)
    
    st.subheader("Hasil Deteksi")
    st.image(result_image, use_container_width=True)
    
    # Tampilkan detail deteksi dalam bentuk tabel
    st.subheader("Detail Deteksi")
    detections = []
    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            detections.append({"Class": class_name, "Confidence": f"{confidence:.2%}"})
    
    if detections:
        st.table(detections)
        st.success(f"Total {len(detections)} objek terdeteksi!")
    else:
        st.warning("Tidak ada objek terdeteksi.")
