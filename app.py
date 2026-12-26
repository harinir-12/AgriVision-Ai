import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from PIL import Image
from datetime import datetime

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------
st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# PROJECT PATHS
# ---------------------------------
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "crop_model.pkl"
DISEASE_MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"
LABEL_PATH = BASE_DIR / "models" / "class_names.json"

# ---------------------------------
# PERMANENT HISTORY
# ---------------------------------
HISTORY_FILE = BASE_DIR / "history.json"

if HISTORY_FILE.exists():
    with open(HISTORY_FILE, "r") as file:
        history_data = json.load(file)
else:
    history_data = []

if "history" not in st.session_state:
    st.session_state.history = history_data

# ---------------------------------
# CUSTOM CSS
# ---------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101820, #172c24);
    color: white;
}

h1, h2, h3 {
    color: #8BE28B !important;
}

section[data-testid="stSidebar"] {
    background-color: #182b22;
}

.stButton button {
    background-color: #159957;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #087c45;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: #203b2d;
    padding: 15px;
    border-radius: 10px;
}
.stApp {
    font-family: 'Arial', sans-serif;
}

.stButton button:hover {
    background-color: #0b7543;
    transform: scale(1.02);
    transition: 0.3s;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# LOAD CROP MODEL
# ---------------------------------
@st.cache_resource
def load_crop_model():
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

# ---------------------------------
# LOAD DISEASE MODEL
# ---------------------------------
@st.cache_resource
def load_disease_model():
    if DISEASE_MODEL_PATH.exists():
        import tensorflow as tf
        return tf.keras.models.load_model(
            DISEASE_MODEL_PATH
        )
    return None

# ---------------------------------
# LOAD CLASS NAMES
# ---------------------------------
def load_class_names():
    if LABEL_PATH.exists():
        with open(LABEL_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None
# ---------------------------------
# DISEASE INFORMATION
# ---------------------------------

DISEASE_INFO = {

    "healthy": {
        "symptoms": "No obvious disease symptoms detected.",
        "treatment": "Continue regular crop monitoring.",
        "prevention": "Maintain good soil health and field hygiene."
    },

    "apple_scab": {
        "symptoms": "Olive-green or dark scabby spots on leaves and fruit.",
        "treatment": "Remove infected fallen leaves and seek agricultural advice.",
        "prevention": "Maintain airflow and avoid prolonged leaf wetness."
    },

    "black_rot": {
        "symptoms": "Dark circular leaf spots and possible fruit rot.",
        "treatment": "Remove infected plant material where appropriate.",
        "prevention": "Maintain field sanitation and monitor plants."
    },

    "cedar_apple_rust": {
        "symptoms": "Yellow-orange spots on apple leaves.",
        "treatment": "Seek local agricultural guidance.",
        "prevention": "Monitor plants and remove affected debris."
    },

    "powdery_mildew": {
        "symptoms": "White powder-like patches on leaves.",
        "treatment": "Improve airflow and consult an agricultural expert.",
        "prevention": "Avoid overcrowding plants."
    },

    "cercospora_leaf_spot_gray_leaf_spot": {
        "symptoms": "Gray or brown rectangular lesions on corn leaves.",
        "treatment": "Seek local agricultural guidance.",
        "prevention": "Practice crop rotation and field sanitation."
    },

    "common_rust_": {
        "symptoms": "Small reddish-brown rust pustules on corn leaves.",
        "treatment": "Consult an agricultural expert.",
        "prevention": "Use suitable resistant varieties where available."
    },

    "northern_leaf_blight": {
        "symptoms": "Long cigar-shaped lesions on corn leaves.",
        "treatment": "Seek agricultural advice for disease management.",
        "prevention": "Practice crop rotation and field hygiene."
    },

    "esca_(black_measles)": {
        "symptoms": "Leaf discoloration and dark streaks on grapevines.",
        "treatment": "Consult a grape disease specialist.",
        "prevention": "Use healthy planting material and protect pruning wounds."
    },

    "leaf_blight_(isariopsis_leaf_spot)": {
        "symptoms": "Brown spots that may enlarge and merge on grape leaves.",
        "treatment": "Remove affected leaves where appropriate.",
        "prevention": "Improve airflow and avoid wet foliage."
    },

    "haunglongbing_(citrus_greening)": {
        "symptoms": "Yellow shoots and unevenly colored citrus leaves.",
        "treatment": "Seek expert diagnosis and agricultural guidance.",
        "prevention": "Use certified planting material and monitor insect vectors."
    },

    "bacterial_spot": {
        "symptoms": "Small dark or water-soaked spots on leaves and fruit.",
        "treatment": "Remove affected material where appropriate and seek advice.",
        "prevention": "Use healthy seeds and avoid overhead watering."
    },

    "early_blight": {
        "symptoms": "Dark spots with concentric rings and yellowing leaves.",
        "treatment": "Remove affected leaves where appropriate.",
        "prevention": "Avoid prolonged leaf wetness and practice crop rotation."
    },

    "late_blight": {
        "symptoms": "Dark or water-soaked-looking leaf patches.",
        "treatment": "Seek prompt local agricultural advice.",
        "prevention": "Monitor crops regularly and avoid prolonged leaf wetness."
    },

    "leaf_scorch": {
        "symptoms": "Brown, scorched-looking areas along leaf edges.",
        "treatment": "Seek expert advice to identify the cause.",
        "prevention": "Maintain suitable watering and field hygiene."
    },

    "leaf_mold": {
        "symptoms": "Yellow patches on upper leaves and mold underneath.",
        "treatment": "Improve ventilation and seek agricultural advice.",
        "prevention": "Reduce excess humidity around plants."
    },

    "septoria_leaf_spot": {
        "symptoms": "Small circular spots with dark borders on leaves.",
        "treatment": "Remove affected lower leaves where appropriate.",
        "prevention": "Avoid overhead watering and maintain field hygiene."
    },

    "spider_mites_two-spotted_spider_mite": {
        "symptoms": "Fine leaf stippling, yellowing and possible webbing.",
        "treatment": "Confirm pest presence and seek local agricultural advice.",
        "prevention": "Monitor leaf undersides regularly."
    },

    "target_spot": {
        "symptoms": "Brown circular spots with target-like rings.",
        "treatment": "Remove affected leaves where appropriate.",
        "prevention": "Maintain airflow and avoid wet foliage."
    },

    "tomato_yellow_leaf_curl_virus": {
        "symptoms": "Yellow curling leaves and stunted plant growth.",
        "treatment": "Seek agricultural advice and manage whitefly vectors.",
        "prevention": "Use healthy seedlings and monitor whiteflies."
    },

    "tomato_mosaic_virus": {
        "symptoms": "Mosaic-like light and dark green leaf patterns.",
        "treatment": "Remove infected plants where appropriate and seek advice.",
        "prevention": "Sanitize tools and use healthy planting material."
    }
}



# ---------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------
st.sidebar.image("assets/logo.png", use_container_width=True)
st.sidebar.title("🌱 AgriVision AI")
st.sidebar.caption("Smart Agriculture Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Crop Recommendation",
        "Disease Detection",
        "Agricultural Insights",
        "History"
    ]
)

st.sidebar.divider()
st.sidebar.info("AI Powered Smart Farming")

# =================================
# HOME PAGE
# =================================
if page == "Home":

    st.image("assets/logo.png", width=180)

    st.title("🌱 AgriVision AI")

    st.header("Smart Agriculture Platform")

    st.write(
        "Welcome to AgriVision AI - An intelligent "
        "agriculture platform powered by Machine Learning."
    )

    st.divider()

    st.subheader("Our Features")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🌾 Crop Recommendation")
        st.write(
            "Recommend suitable crops using soil "
            "nutrients and weather conditions."
        )

    with col2:
        st.markdown("### 🌿 Disease Detection")
        st.write(
            "Analyze plant leaf images using "
            "an AI classification model."
        )

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("### 📊 Agricultural Insights")
        st.write(
            "Learn about smart farming and "
            "agricultural technologies."
        )

    with col4:
        st.markdown("### 📜 History")
        st.write(
            "View previous crop and disease predictions."
        )

    st.divider()

    st.success("Welcome to AgriVision AI!")

# =================================
# CROP RECOMMENDATION
# =================================
elif page == "Crop Recommendation":

    st.title("🌾 Crop Recommendation System")

    st.write(
        "Enter soil and weather details "
        "to get a suitable crop recommendation."
    )

    st.divider()

    st.subheader("Soil Nutrients")

    col1, col2, col3 = st.columns(3)

    with col1:
        nitrogen = st.number_input(
            "Nitrogen (N)", 0.0, 200.0, 50.0
        )

    with col2:
        phosphorus = st.number_input(
            "Phosphorus (P)", 0.0, 200.0, 40.0
        )

    with col3:
        potassium = st.number_input(
            "Potassium (K)", 0.0, 250.0, 40.0
        )

    st.subheader("Weather and Soil Conditions")

    col4, col5, col6 = st.columns(3)

    with col4:
        temperature = st.number_input(
            "Temperature (°C)", 0.0, 55.0, 25.0
        )

    with col5:
        humidity = st.number_input(
            "Humidity (%)", 0.0, 100.0, 70.0
        )

    with col6:
        ph = st.number_input(
            "Soil pH", 0.0, 14.0, 6.5
        )

    rainfall = st.number_input(
        "Rainfall (mm)", 0.0, 5000.0, 100.0
    )

    if st.button("🌾 Recommend Crop", type="primary"):

        try:
            model = load_crop_model()

            if model is None:
                st.error("Crop model file not found.")
            else:
                features = pd.DataFrame(
                    [[
                        nitrogen,
                        phosphorus,
                        potassium,
                        temperature,
                        humidity,
                        ph,
                        rainfall
                    ]],
                    columns=[
                        "N", "P", "K",
                        "temperature", "humidity",
                        "ph", "rainfall"
                    ]
                )

                prediction = model.predict(features)[0]

                st.subheader("🌱 Recommended Crop")

                st.success(
                    f"Best Recommended Crop: {str(prediction).upper()}"
                )
            
                st.session_state.history.append({
                    "Date": datetime.now().strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                    "Type": "Crop Recommendation",
                    "Result": str(prediction)
                })
                with open(HISTORY_FILE, "w") as file:
                    json.dump(st.session_state.history, file, indent=4)
        except Exception as e:
            st.error(f"Prediction Error: {e}")

# =================================
# DISEASE DETECTION
# =================================
elif page == "Disease Detection":

    st.title("🌿 Plant Disease Detection")

    st.write(
        "Upload a plant leaf image to analyze "
        "its condition using AI."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Plant Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded Image")
            st.image(
                image,
                use_container_width=True
            )

        with col2:
            st.subheader("Image Information")
            st.write("File:", uploaded_file.name)
            st.write("Image Size:", image.size)

        if st.button("🔍 Analyze Plant Disease"):

            if not DISEASE_MODEL_PATH.exists() or not LABEL_PATH.exists():

                st.error(
                    "Disease model files missing. "
                    "Check the models folder."
                )

            else:
                try:
                    model = load_disease_model()
                    class_names = load_class_names()

                    if isinstance(class_names, dict):
                        class_names = list(class_names.values())

                    image_input = image.resize((224, 224))
                    image_array = np.array(
                        image_input,
                        dtype=np.float32
                    ) 

                    image_array = np.expand_dims(
                        image_array, axis=0
                    )

                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )[0]

                    index = int(np.argmax(predictions))
                    confidence = float(predictions[index])

                    disease = str(class_names[index])

                    st.subheader("🌱 Detection Result")

                    st.metric(
                        "Prediction Confidence",
                        f"{confidence * 100:.2f}%"
                    )

                    if confidence < 0.70:
                        st.warning(
                            "Low-confidence prediction. "
                            "Please verify with an agricultural expert."
                        )
                    else:
                        disease_key = disease.lower().split("___")[-1].replace(" ", "_")

                        if "healthy" in disease_key:
                            st.success(f"Plant Condition: {disease}")
                        else:
                            st.warning(f"Predicted Disease: {disease}")

                        info = DISEASE_INFO.get(
                            disease_key,
                            {
                                "symptoms": "Verify symptoms with an expert.",
                                "treatment": "Confirm diagnosis before treatment.",
                                "prevention": "Maintain good crop hygiene."
                            }
                        )

                        st.markdown("### 🔬 Symptoms")
                        st.write(info["symptoms"])

                        st.markdown("### 💊 Treatment Guidance")
                        st.write(info["treatment"])

                        st.markdown("### 🛡️ Prevention")
                        st.write(info["prevention"])

                    st.session_state.history.append({
                        "Date": datetime.now().strftime(
                            "%Y-%m-%d %H:%M"
                        ),
                        "Type": "Disease Detection",
                        "Result": disease
                    })
                    with open(HISTORY_FILE, "w") as file:
                        json.dump(st.session_state.history, file, indent=4)
                    
                    st.caption(
                        "AI results are preliminary. "
                        "Confirm important diagnoses with an expert."
                    )

                except Exception as e:
                    st.error(f"Detection Error: {e}")

# =================================
# AGRICULTURAL INSIGHTS
# =================================
elif page == "Agricultural Insights":

    st.title("🌱 Agricultural Insights")

    st.write(
        "Discover smart farming practices, "
        "modern agricultural technologies and sustainable solutions."
    )

    st.divider()

    # OVERVIEW
    st.subheader("📊 Agriculture Knowledge Center")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Smart Farming", "Technology")

    with col2:
        st.metric("Soil Management", "Essential")

    with col3:
        st.metric("AI Agriculture", "Innovation")

    st.divider()

    # AGRICULTURE TOPICS
    st.subheader("🌾 Explore Agricultural Topics")

    topics = [
        (
            "🌱 Smart Farming",
            "Smart farming uses technology, sensors and data "
            "to improve agricultural decision-making.",
            "Farmers can monitor crops, soil conditions and "
            "weather information to make better decisions."
        ),
        (
            "💧 Water Management",
            "Efficient irrigation and soil moisture monitoring "
            "help conserve water resources.",
            "Drip irrigation, rainwater harvesting and proper "
            "irrigation scheduling can reduce water wastage."
        ),
        (
            "🌾 Soil Health",
            "Healthy soil supports strong plant growth and "
            "better agricultural productivity.",
            "Regular soil testing helps farmers understand "
            "soil pH and nutrient levels."
        ),
        (
            "🌿 Plant Health",
            "Regular crop monitoring helps identify possible "
            "disease symptoms at an early stage.",
            "Farmers should inspect leaves, stems and fruits "
            "regularly for unusual changes."
        ),
        (
            "🤖 Artificial Intelligence",
            "Artificial Intelligence supports modern "
            "agricultural decision-making.",
            "Machine Learning can help recommend suitable crops "
            "and classify possible plant diseases."
        ),
        (
            "🌧️ Weather Monitoring",
            "Weather information helps farmers plan agricultural activities.",
            "Monitoring rainfall, temperature and humidity "
            "can support better crop management."
        ),
        (
            "🧪 Fertilizer Management",
            "Balanced nutrient management supports healthy crop growth.",
            "Use soil test results to understand nutrient "
            "requirements before applying fertilizers."
        ),
        (
            "🐛 Pest Management",
            "Pest monitoring helps reduce crop damage.",
            "Regular field inspection and integrated pest "
            "management can help protect crops."
        ),
        (
            "♻️ Sustainable Agriculture",
            "Sustainable agriculture protects natural resources.",
            "Crop rotation, composting and responsible water "
            "use support long-term soil health."
        ),
        (
            "📈 Data-Driven Farming",
            "Agricultural data helps farmers make informed decisions.",
            "Crop records, weather information and soil data "
            "can support better farm planning."
        )
    ]

    for i in range(0, len(topics), 2):

        col1, col2 = st.columns(2)

        for col, topic in zip(
            [col1, col2],
            topics[i:i+2]
        ):

            with col:
                with st.container(border=True):

                    st.subheader(topic[0])

                    st.write(topic[1])

                    with st.expander("Learn More"):
                        st.write(topic[2])

    st.divider()

    st.success(
        "🌱 Smart agriculture combines technology, "
        "knowledge and sustainable farming practices."
    )

# =================================
# HISTORY
# =================================
elif page == "History":

    st.title("📜 Prediction History")

    st.write(
        "View your previous crop and disease predictions."
    )

    st.divider()

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History CSV",
            data=csv,
            file_name="agrivision_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No prediction history available yet.")

# ---------------------------------
# FOOTER
# ---------------------------------
st.divider()

st.caption(
    "© 2026 AgriVision AI | Smart Agriculture Platform"
)
