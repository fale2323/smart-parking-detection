# 🚗 Smart Parking Detection

Sistem deteksi kendaraan pada area parkir menggunakan YOLOv8, dibangun sebagai bagian dari upskilling praktis di bidang Computer Vision dan MLOps. Proyek ini mencakup keseluruhan siklus: training model, evaluasi, optimasi, deployment API, hingga dashboard visual — dijalankan sepenuhnya pada laptop **CPU-only** (AMD Ryzen 5 7000 series, tanpa GPU diskret).

## 📋 Ringkasan Proyek

Model mendeteksi 2 kelas objek pada gambar area parkir:
- **CARS** — slot yang terisi kendaraan
- **EMPTY** — slot parkir kosong

## 🛠️ Tech Stack

| Kategori | Tools |
|---|---|
| Model | YOLOv8n (Ultralytics) |
| Training | Google Colab (GPU T4, gratis) |
| Deployment | FastAPI, Docker |
| Dashboard | Streamlit |
| Dataset | Roboflow — [Car Park Slot Detection](https://universe.roboflow.com/car-park/car-park-slot-detection-using-yolov8) (2190 gambar) |

## 📊 Hasil Training

Model dilatih 30 epoch di Google Colab (±19 menit menggunakan GPU T4).

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.778 | 0.978 | 0.985 | 0.985 |
| CARS | 0.639 | 1.0 | 0.99 | 0.99 |
| EMPTY | 0.917 | 0.957 | 0.979 | 0.979 |

## ⚡ Optimasi Model: PyTorch vs ONNX

Dilakukan benchmark perbandingan format model untuk inference di CPU.

| Format | Avg Inference Time (20 runs, 5 warmup) |
|---|---|
| PyTorch (.pt) | 192.26 ms |
| ONNX (.onnx) | 353.26 ms |

**Temuan:** Kontra-intuitif, PyTorch native ~1.8x lebih cepat dibanding ONNX untuk model YOLOv8n ini saat dijalankan lewat Ultralytics wrapper di CPU. Kemungkinan disebabkan optimasi oneDNN bawaan PyTorch modern untuk CPU, serta overhead tambahan dari ONNX Runtime session saat dipanggil lewat wrapper (bukan native API). Temuan ini konsisten dengan laporan pengguna lain di [GitHub Issues resmi Ultralytics](https://github.com/ultralytics/ultralytics/issues), sehingga bukan anomali pada setup ini.

**Keputusan:** Menggunakan format `.pt` untuk deployment, berdasarkan hasil benchmark aktual — bukan asumsi umum bahwa ONNX selalu lebih cepat.

## 🚀 Deployment

### REST API (FastAPI + Docker)

Model dibungkus sebagai REST API dengan endpoint `/predict`, di-containerize menggunakan Docker untuk portabilitas.

```bash
docker build -t smart-parking-api .
docker run -d -p 8000:8000 --name smart-parking-container smart-parking-api
```

Contoh request:
```bash
curl -X POST 'http://localhost:8000/predict' \
  -H 'Content-Type: multipart/form-data' \
  -F 'file=@data/test_parking.jpg'
```

**Catatan performa:** cold start pertama ~1.7-6.3 detik (proses pemanasan model), request selanjutnya stabil di ~236-244ms — konsisten dengan benchmark inference murni.

### Dashboard Visual (Streamlit)

```bash
streamlit run src/dashboard.py
```

Dashboard interaktif untuk upload gambar dan melihat hasil deteksi secara visual (bounding box + tabel confidence) tanpa perlu berinteraksi langsung dengan API.

## 🔍 Analisis Keterbatasan Model (Error Analysis)

Dilakukan pengujian model pada gambar di luar distribusi dataset training untuk memahami batasan generalisasi.

**Metodologi:** Model diuji pada 2 foto parkiran eksternal (Wikimedia Commons) dengan kondisi berbeda dari data training — foto wide-shot berisi puluhan hingga ratusan kendaraan (Dodger Stadium Parking Lot, Tel Aviv parking lot).

**Hasil:** Pada kedua foto, model gagal mendeteksi kendaraan secara individual — alih-alih menghasilkan banyak bounding box (1 per mobil), model menghasilkan 1 bounding box besar yang mencakup seluruh area padat kendaraan.

**Investigasi akar masalah:** Hipotesis awal (perbedaan sudut kamera aerial vs eye-level) diverifikasi langsung terhadap sampel gambar dataset training. Hasil verifikasi menunjukkan dataset training justru turut memuat foto bersudut aerial/top-down, sehingga hipotesis awal dikoreksi.

**Kesimpulan revisi:** Variabel penentu bukanlah sudut kamera semata, melainkan **skala objek relatif terhadap frame**. Dataset training didominasi foto close-up dengan 1-2 kendaraan besar mengisi sebagian besar frame, sementara kegagalan konsisten terjadi pada foto wide-shot dengan banyak kendaraan berukuran kecil dalam satu frame. Ini juga sejalan dengan resolusi training (`imgsz=640`) yang menyebabkan detail objek kecil hilang saat gambar besar di-resize.

**Rekomendasi pengembangan lanjutan:**
- Menambah data training dengan variasi skala objek (foto wide-shot berisi banyak kendaraan kecil)
- Menerapkan teknik *image tiling* — memecah gambar besar menjadi beberapa bagian sebelum inference, lalu menggabungkan hasil deteksi
- Menaikkan `imgsz` saat training (misal ke 1280) untuk mempertahankan detail objek kecil

## 📁 Struktur Proyek

smart-parking-detection/
├── models/          # best.pt, best.onnx
├── src/             # api.py, dashboard.py, test_inference.py, dll
├── data/            # gambar sample untuk testing
├── outputs/         # hasil inference tersimpan
├── Dockerfile
├── requirements.txt
└── README.md
## 🖥️ Environment

Dikembangkan dan diuji pada:
- OS: Windows 11 + WSL2 (Ubuntu 22.04)
- CPU: AMD Ryzen 5 7000 series (tanpa GPU diskret)
- Training: Google Colab (GPU T4 gratis)
