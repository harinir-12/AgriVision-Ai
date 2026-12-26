🌐 Live Demo: https://agrivision-ai-wrkxhev3ifjx7g8z9hehnu.streamlit.app/
# 🌱 AgriVision AI – Smart Agriculture Platform

An AI-powered Smart Agriculture Platform built using Python, Streamlit, Machine Learning and Deep Learning.

AgriVision AI helps farmers make informed agricultural decisions through crop recommendations, plant disease detection and agricultural insights.

## 🚀 Features

### 🌾 1. Crop Recommendation
- Recommends suitable crops based on soil and environmental conditions.
- Uses Nitrogen (N), Phosphorus (P), Potassium (K), temperature, humidity, pH and rainfall.
- Machine Learning-based prediction.

### 🌿 2. Plant Disease Detection
- Upload a plant leaf image.
- Uses a Deep Learning image classification model.
- Supports 38 plant disease and healthy-leaf classes.
- Displays predicted disease, symptoms, treatment guidance and prevention information.

### 📊 3. Agricultural Insights
Provides information about:
- Smart Farming
- Water Management
- Soil Health
- Plant Health
- Artificial Intelligence
- Weather Monitoring
- Fertilizer Management
- Pest Management
- Sustainable Agriculture
- Data-Driven Farming

### 📜 4. Prediction History
- View previous predictions.
- Track crop and disease prediction records.
- Download prediction history as a CSV file.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application |
| Pandas | Data handling |
| NumPy | Numerical operations |
| Scikit-learn | Crop recommendation |
| TensorFlow / Keras | Disease classification |
| Pillow | Image processing |
| Plotly | Data visualization |

## 📁 Project Structure

```text
AgriVision-Ai/
│
├── app.py
├── app_backup.py
├── README.md
├── requirements.txt
├── history.json
│
├── assets/
│   └── logo.png
│
├── models/
│   ├── crop_model.pkl
│   ├── crop_model.py
│   ├── plant_disease_model.keras
│   └── class_names.json
│
├── data/
│   └── Crop_recommendation.csv
│
└── utils/
    ├── database.py
    ├── prediction.py
    └── weather.py
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd AgriVision-Ai
```

### Step 3: Create a Virtual Environment

```bash
python3 -m venv .venv
```

### Step 4: Activate the Environment

For Ubuntu / Linux:

```bash
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

Use a Python version supported by the TensorFlow version specified in your environment.

### Step 6: Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 🎯 Project Objective

The objective of AgriVision AI is to support smarter and more efficient agriculture by combining Artificial Intelligence, Machine Learning and Deep Learning technologies.

## 🔮 Future Enhancements

- Live weather integration.
- Multilingual farmer assistance.
- More crop and disease datasets.
- Advanced agricultural analytics.
- Mobile-friendly experience.

## ⚠️ Disclaimer

AI predictions are preliminary and should be verified with agricultural experts before making important farming decisions. Treatment recommendations should be confirmed locally.

## 👩‍💻 Project

**Project Name:** AgriVision AI  
**Category:** Artificial Intelligence / Machine Learning  
**Domain:** Smart Agriculture  
**Framework:** Streamlit

---

**Developed as an AI-powered Smart Agriculture Project.** 🌱
