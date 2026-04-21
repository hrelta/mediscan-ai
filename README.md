# 🩺 MediScan AI – Universal Smart Health Screening Platform

MediScan AI adalah platform screening kesehatan berbasis web yang menggunakan AI dan computer vision untuk mendeteksi kondisi kesehatan secara real-time langsung dari kamera browser — tanpa perlu install aplikasi apapun.

Project ini dibuat sebagai demo platform kesehatan pintar yang dapat diakses dari laptop, smartphone, tablet, maupun webcam external.

---

## ✨ Fitur Utama

| Fitur | Status | Keterangan |
|-------|--------|------------|
| Face Detection | ✅ Aktif | Deteksi wajah real-time dengan confidence score dan bounding box |
| Fatigue Detection | ✅ Aktif | Deteksi kantuk menggunakan metode Eye Aspect Ratio (EAR) |
| Mask Detection | ✅ Aktif | Deteksi pemakaian masker wajah |
| Emotion Recognition | ⚠️ Unstable | Deteksi emosi menggunakan FER — sedang dalam perbaikan dependency |
| Dark / Light Mode | ✅ Aktif | Toggle tema gelap dan terang |
| Responsive UI | ✅ Aktif | Mendukung desktop dan mobile |

> ⚠️ **Catatan:** Fitur Emotion Recognition saat ini mengalami kendala kompatibilitas library `fer` dengan `protobuf` dan `tensorflow`. Fitur ini mungkin tidak berjalan di semua environment. Perbaikan sedang dalam proses.

---

## 🛠️ Tech Stack

- **Frontend:** HTML · CSS · JavaScript (Browser Camera API / getUserMedia)
- **Backend:** Python Flask
- **AI / Computer Vision:** OpenCV · MediaPipe · FER · NumPy
- **Lainnya:** Flask-CORS · Pillow

---

## 🚀 Quick Start

### 1. Clone repository
```bash
git clone https://github.com/hrelta/mediscan-ai.git
cd mediscan-ai
```

### 2. Buat virtual environment
```bash
python -m venv venv
venv\Scripts\activate.bat   # Windows
source venv/bin/activate    # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Jalankan server
```bash
python app.py
```

### 5. Buka browser
```
http://127.0.0.1:5000
```

---

## 📁 Struktur Project

```
mediscan-ai/
├── app.py                  # Flask backend & API routes
├── detection_modules.py    # AI detection logic (face, fatigue, emotion, mask)
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Main dashboard UI
├── static/
│   ├── css/style.css       # Styling (dark/light theme)
│   └── js/script.js        # Camera access & frontend logic
└── README.md
```

---

## ⚙️ Cara Kerja

```
Browser (getUserMedia)
    → Capture frame tiap 500ms
    → POST ke Flask /api/analyze
    → MediaPipe: Face Detection + Face Mesh
    → EAR calculation → Fatigue level
    → FER → Emotion label
    → Pixel analysis → Mask status
    → Return JSON → Update UI
```

---

## ⚠️ Known Issues

- **Emotion Detection** — `fer` library membutuhkan `protobuf==3.x` namun `mediapipe` terbaru membutuhkan `protobuf==4.x`. Kedua library ini saling konflik. Solusi sedang dalam proses.
- **Mask Detection** — Akurasi terbatas untuk masker berwarna gelap atau pola ramai.
- **EAR Detection** — Pengguna berkacamata tebal mungkin menghasilkan EAR score yang tidak akurat.

---

## 📌 Disclaimer

> MediScan AI dibuat untuk tujuan demonstrasi dan edukasi. **Bukan merupakan alat diagnosis medis.** Selalu konsultasikan kondisi kesehatan Anda kepada tenaga medis profesional.

---

*MediScan AI © 2025 · by hrelta*