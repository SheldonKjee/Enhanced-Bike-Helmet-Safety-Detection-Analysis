<div align="center">

# 🏍️ Enhanced Bike Helmet Safety Detection & Analysis

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Real-time motorcycle helmet detection system powered by YOLOv8 with an interactive Streamlit dashboard for road safety compliance analysis.**

[Features](#-features) • [Demo](#-demo) • [Installation](#-installation) • [Usage](#-usage) • [Tech Stack](#-tech-stack)

</div>

---

## 📖 Overview

This application uses state-of-the-art **YOLOv8** deep learning model to detect motorcycles, helmets, and riders in real-time. It calculates safety compliance scores, identifies overcrowding violations, and provides comprehensive analytics through an intuitive dashboard.

### 🎯 What It Detects

| Class | Description | Icon |
|-------|-------------|------|
| **Bike** | Motorcycles and two-wheelers | 🏍️ |
| **Helmet** | Safety helmets on riders | ⛑️ |
| **Person** | Riders and passengers | 👤 |
| **Head** | Unprotected heads (no helmet) | ⚠️ |

---

## ✨ Features

### 🔍 Detection Capabilities
- ✅ Real-time object detection using YOLOv8
- ✅ Smart helmet-to-head matching algorithm (IoU + Distance)
- ✅ Overcrowding detection (>2 people per bike)
- ✅ Object tracking with ByteTrack/BotSort

### 📊 Analytics Dashboard
- ✅ Live safety risk scoring (0-100 scale)
- ✅ Helmet compliance percentage
- ✅ Detection history tracking
- ✅ Interactive Plotly visualizations

### 📹 Multiple Input Sources
- ✅ **Image Upload** - JPG, PNG, JPEG
- ✅ **Video Upload** - MP4, AVI, MOV
- ✅ **Webcam** - Real-time camera feed
- ✅ **YouTube** - Direct URL processing

---

## 🎬 Demo

### Sample Detection Output

<div align="center">

| Original Image | Detection Result |
|:-------------:|:----------------:|
| ![Original](images/BikesHelmets6.png) | ![Detected](images/BikesHelmets6_detected.jpg) |

</div>

### Dashboard Preview

```
┌─────────────────────────────────────────────────────────────────┐
│  🏍️ Bike Helmet Safety Detection Dashboard                     │
├─────────────────┬───────────────────────────────────────────────┤
│                 │                                               │
│  ⚙️ Settings    │   📊 Analytics Panel                         │
│                 │   ┌─────────┬─────────┬─────────┬─────────┐  │
│  Confidence:    │   │ Bikes   │ Helmets │ Heads   │ Risk    │  │
│  [====40%====]  │   │   3     │   2     │   3     │  67%    │  │
│                 │   └─────────┴─────────┴─────────┴─────────┘  │
│  Source:        │                                               │
│  ○ Image        │   🖼️ Detection Display                       │
│  ○ Video        │   ┌───────────────────────────────────────┐  │
│  ● Webcam       │   │                                       │  │
│  ○ YouTube      │   │     [Live Detection Feed]             │  │
│                 │   │                                       │  │
│  [Detect]       │   └───────────────────────────────────────┘  │
│                 │                                               │
└─────────────────┴───────────────────────────────────────────────┘
```

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git

### Step-by-Step Setup

#### 1️⃣ Clone the Repository
```bash
git clone https://github.com/SheldonKjee/Enhanced-Bike-Helmet-Safety-Detection-Analysis.git
cd Enhanced-Bike-Helmet-Safety-Detection-Analysis
```

#### 2️⃣ Create Virtual Environment

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

#### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

#### 4️⃣ Run the Application
```bash
streamlit run app.py
```

#### 5️⃣ Open in Browser
The app will automatically open at `http://localhost:8501`

---

## 📖 Usage

### Quick Start Guide

1. **Launch the app** using `streamlit run app.py`
2. **Select input source** from the sidebar (Image/Video/Webcam/YouTube)
3. **Adjust confidence threshold** using the slider (default: 40%)
4. **Upload or capture** your media
5. **Click "Detect Objects"** to run detection
6. **View results** with bounding boxes and analytics

### Configuration Options

| Setting | Default | Description |
|---------|---------|-------------|
| Confidence Threshold | 0.40 | Minimum detection confidence |
| Tracker | ByteTrack | Object tracking algorithm |
| Helmet-Head Distance | 100px | Max distance for matching |
| Overcrowding Threshold | 150px | Distance for rider counting |

---

## 🛠️ Tech Stack

<div align="center">

| Category | Technology |
|----------|------------|
| **ML Framework** | ![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=flat-square) |
| **Web Framework** | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) |
| **Computer Vision** | ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white) |
| **Visualization** | ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white) |
| **Language** | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) |

</div>

### Core Dependencies

```
ultralytics>=8.1.8    # YOLOv8 model inference
streamlit>=1.30.0     # Web application framework
opencv-python         # Image/video processing
plotly                # Interactive charts
pillow                # Image manipulation
pytube                # YouTube video support
streamlit-webrtc      # Webcam streaming
```

---

## 📁 Project Structure

```
Enhanced-Bike-Helmet-Safety-Detection-Analysis/
│
├── 📄 app.py                 # Main Streamlit application
├── 📄 helper.py              # Detection & video processing helpers
├── 📄 settings.py            # Configuration and paths
│
├── 📁 weights/
│   ├── best.pt               # Trained YOLOv8 model (best)
│   └── last.pt               # Latest checkpoint
│
├── 📁 images/                # Sample images for testing
├── 📁 videos/                # Sample videos for testing
├── 📁 assets/                # Static assets
│
├── 📄 requirements.txt       # Python dependencies
└── 📄 README.md              # Documentation
```

---

## 📊 Analytics Metrics

The system tracks and displays:

| Metric | Description |
|--------|-------------|
| **Total Bikes** | Number of motorcycles detected |
| **Total Helmets** | Number of helmets detected |
| **Total Heads** | Number of riders/passengers |
| **Helmet Compliance** | Percentage of protected riders |
| **Risk Score** | Safety score (0-100, higher = safer) |
| **Overcrowding** | Bikes with >2 riders |

---

## ⚠️ Troubleshooting

### Common Issues

<details>
<summary><b>OpenCV Import Error</b></summary>

If you encounter OpenCV-related errors, try:
```bash
pip uninstall opencv-python opencv-python-headless opencv-contrib-python
pip install opencv-python==4.9.0.80
```
</details>

<details>
<summary><b>CUDA/GPU Issues</b></summary>

For CPU-only systems, the model will automatically use CPU. For GPU acceleration, ensure you have:
- NVIDIA GPU with CUDA support
- CUDA Toolkit installed
- cuDNN installed
</details>

<details>
<summary><b>Webcam Not Working</b></summary>

- Ensure your browser has camera permissions
- Try a different browser (Chrome recommended)
- Check if another application is using the camera
</details>

---

## 🎯 Use Cases

- 🚦 **Traffic Safety Monitoring** - Automated compliance checking
- 🏙️ **Smart City Solutions** - Integration with surveillance systems
- 👮 **Law Enforcement** - Traffic violation detection assistance
- 📚 **Research & Education** - Computer vision learning projects
- 🔬 **Data Collection** - Helmet usage statistics gathering

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- 🐛 Report bugs
- 💡 Suggest features
- 🔧 Submit pull requests

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👨‍💻 Author

**Sheldon Kjee**

[![GitHub](https://img.shields.io/badge/GitHub-SheldonKjee-181717?style=flat-square&logo=github)](https://github.com/SheldonKjee)

---

<div align="center">

**⭐ Star this repo if you find it helpful!**

Made with ❤️ for Road Safety

</div>
