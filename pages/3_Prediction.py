
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sklearn


# Page Config
st.set_page_config(
    page_title="Prediction - Medical Condition",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load resources
@st.cache_resource
def load_resources():
    # Paths are relative to the root execution directory (where app.py is)
    model = pickle.load(open('model1.pkl', 'rb'))
    preprocessors = pickle.load(open('preprocessors.pkl', 'rb'))
    return model, preprocessors

try:
    model, P = load_resources()
except Exception as e:
    st.error(f"Error loading model or preprocessors: {e}")
    st.stop()


# Custom CSS for Premium Design (Unified Design System)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700;800&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
        background-color: #02020a; 
        color: #e0e7ff;
    }
    
    .stApp {
        background-color: #02020a;
        background-image: 
            radial-gradient(circle at 10% 20%, rgba(79, 70, 229, 0.08) 0%, transparent 20%),
            radial-gradient(circle at 90% 80%, rgba(236, 72, 153, 0.08) 0%, transparent 20%);
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #050510 !important;
        background-image: linear-gradient(180deg, #050510 0%, #0a0a20 100%) !important;
        border-right: 1px solid rgba(79, 70, 229, 0.1);
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #a8c0ff;
        font-weight: 500;
    }
    
    [data-testid="stSidebarNav"] {
        padding-top: 2rem;
    }
    
    [data-testid="stSidebarNav"] ul {
        padding-top: 1rem;
    }

    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-20px); }
        100% { transform: translateY(0px); }
    }
    
    .animate-float {
        animation: float 6s ease-in-out infinite;
    }
    
    .animate-fade-in {
        animation: fadeIn 0.8s ease-out forwards;
    }

    /* Titles and Headers */
    h1 {
        font-weight: 800;
        background: linear-gradient(90deg, #4f46e5, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem !important;
        text-align: center;
        padding-bottom: 1rem;
        text-shadow: 0 10px 30px rgba(79, 70, 229, 0.3);
    }
    
    h3 {
        color: #818cf8 !important;
        font-weight: 700;
        font-size: 1.6rem;
        margin-top: 2rem;
        border-bottom: 1px solid rgba(129, 140, 248, 0.2);
        padding-bottom: 10px;
    }

    /* Form Container */
    [data-testid="stForm"] {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid #1e293b;
        border-radius: 20px;
        padding: 30px;
        backdrop-filter: blur(10px);
    }

    /* Input Fields Styling */
    .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
        background-color: #0f172a !important;
        border: 1px solid #334155 !important;
        color: white !important;
        border-radius: 10px !important;
    }
    
    /* Button Styling */
    div.stButton {
        text-align: center !important;
    }
    .stButton > button {
        background: linear-gradient(45deg, #4f46e5, #ec4899);
        color: white;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.8rem 2.5rem !important;
        font-size: 1.3rem !important;
        font-weight: 700 !important;
        width: auto !important;
        margin: 20px auto !important;
        display: inline-block !important;
        transition: all 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
        box-shadow: 0 4px 15px rgba(79, 70, 229, 0.4) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) scale(1.05) !important;
        box-shadow: 0 10px 25px rgba(79, 70, 229, 0.5) !important;
        color: white !important;
    }

    /* Hero Section Specifics */
    .hero-container {
        background: rgba(255, 255, 255, 0.02); 
        padding: 40px;
        border-radius: 20px;
        text-align: left;
        border: 1px solid rgba(255,255,255,0.05);
        backdrop-filter: blur(5px);
        margin-bottom: 40px;
    }
    
    .hero-title {
        font-weight: 800;
        margin: 0;
        background: linear-gradient(90deg, #4f46e5, #ec4899); 
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.2rem;
        text-shadow: 0 10px 30px rgba(79, 70, 229, 0.3);
    }
    
    .hero-subtitle {
        font-size: 1.2rem;
        color: #e5e7eb;
        margin-top: 15px;
        font-weight: 400;
        line-height: 1.6;
    }

    /* Prediction Cards */
    .prediction-box-success {
        background: linear-gradient(135deg, #064e3b 0%, #065f46 100%);
        padding: 2.5rem;
        border-radius: 20px;
        border: 1px solid #10b981;
        text-align: center;
        margin-top: 2rem;
        box-shadow: 0 0 30px rgba(16, 185, 129, 0.4);
        animation: fadeIn 0.8s ease-out;
    }

    .prediction-box-warning {
        background: linear-gradient(135deg, #500724 0%, #831843 100%);
        padding: 2.5rem;
        border-radius: 20px;
        border: 1px solid #f472b6;
        text-align: center;
        margin-top: 2rem;
        box-shadow: 0 0 30px rgba(236, 72, 153, 0.5);
        animation: shake 0.5s ease-in-out;
    }
    
    @keyframes shake {
        0%, 100% { transform: translateX(0); }
        25% { transform: translateX(-10px); }
        75% { transform: translateX(10px); }
    }
</style>
""", unsafe_allow_html=True)

# --- HERO SECTION ---
import os
import base64

col1, col2 = st.columns([3, 2], gap="medium")

with col1:
    st.markdown("""
        <div class="animate-fade-in hero-container">
            <h1 class="hero-title">Medical Condition Prediction</h1>
            <p class="hero-subtitle">
                Advanced AI-powered diagnostics <br> 
                <span style="color: #a8c0ff; font-size: 1rem;">Analyzing complex health metrics to predict underlying medical conditions with high accuracy.</span>
            </p>
        </div>
    """, unsafe_allow_html=True)

with col2:
    image_path = "hero_image.jpg"
    if os.path.exists(image_path):
         with open(image_path, "rb") as f:
            img_data = base64.b64encode(f.read()).decode()
         st.markdown(f"""
            <div class="animate-float" style="display: flex; justify-content: center; align-items: center;">
                <img src="data:image/jpeg;base64,{img_data}" style="width: 100%; border-radius: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.5);">
            </div>
        """, unsafe_allow_html=True)

# Input Form
with st.form("input_form"):
    st.markdown("### 👤 Patient Demographics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        age = st.number_input("Age", min_value=0, max_value=120, value=30)
    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"])
    with col3:
        family_history = st.selectbox("Family History", ["No", "Yes"])
    with col4:
        length_of_stay = st.number_input("Hospital Stay (Days)", min_value=0, value=1)

    st.markdown("### 🩺 Vital Signs & Biometrics")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        bmi = st.number_input("BMI", min_value=0.0, value=25.0)
    with col2:
        blood_pressure = st.number_input("Blood Pressure", min_value=0.0, value=120.0)
    with col3:
        oxygen_saturation = st.number_input("O2 Saturation (%)", min_value=0.0, value=98.0)
    with col4:
        sleep_hours = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, value=7.0)

    st.markdown("### 🧪 Lab Results")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        glucose = st.number_input("Glucose", min_value=0.0, value=100.0)
    with col2:
        cholesterol = st.number_input("Cholesterol", min_value=0.0, value=200.0)
    with col3:
        triglycerides = st.number_input("Triglycerides", min_value=0.0, value=150.0)
    with col4:
        hba1c = st.number_input("HbA1c", min_value=0.0, value=5.5)

    st.markdown("### 🧘 Lifestyle & Habits")
    col1, col2, col3 = st.columns(3)
    with col1:
        smoking = st.selectbox("Smoking", ["No", "Yes"])
        alcohol = st.selectbox("Alcohol", ["No", "Yes"])
    with col2:
        physical_activity = st.number_input("Physical Activity Score", value=5.0)
    with col2:
        diet_score = st.number_input("Diet Score", value=5.0)
    with col3:
        stress_level = st.slider("Stress Level", 0, 10, 5)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Perfectly center the button using st.columns with specific ratios
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        submit = st.form_submit_button("📊 ANALYZE & PREDICT")

if submit:
    # 1. Create DataFrame from input
    data = {
        'Age': [age],
        'Gender': [gender],
        'Glucose': [glucose],
        'Blood Pressure': [blood_pressure],
        'BMI': [bmi],
        'Oxygen Saturation': [oxygen_saturation],
        'LengthOfStay': [length_of_stay],
        'Cholesterol': [cholesterol],
        'Triglycerides': [triglycerides],
        'HbA1c': [hba1c],
        'Smoking': [1 if smoking == "Yes" else 0],
        'Alcohol': [1 if alcohol == "Yes" else 0],
        'Physical Activity': [physical_activity],
        'Diet Score': [diet_score],
        'Family History': [1 if family_history == "Yes" else 0],
        'Stress Level': [stress_level],
        'Sleep Hours': [sleep_hours]
    }
    df = pd.DataFrame(data)

    # 2. Feature Engineering
    df['Health_Risk_Index'] = (
        df['BMI'] +
        df['Cholesterol'] / 100 +
        df['Glucose'] / 100 +
        df['Stress Level']
    )

    df['Lifestyle_Score'] = (
        df['Physical Activity'] +
        df['Diet Score'] -
        df['Smoking'] -
        df['Alcohol']
    )

    # Age_Group
    df['Age_Group'] = pd.cut(
        df['Age'],
        bins=[0, 30, 45, 60, 100],
        labels=['Young', 'Adult', 'Middle_Age', 'Senior']
    )

    # 3. Encoding
    try:
        df['Gender'] = P['le_gender'].transform(df['Gender'])
    except ValueError:
        df['Gender'] = 0

    # Age_Group Dummies
    df = pd.get_dummies(df, columns=['Age_Group'])

    # Ensure all expected columns exist
    expected_cols = P['final_feature_names']
    df_final = df.reindex(columns=expected_cols, fill_value=0)

    # 4. Scaling
    num_cols = P['num_cols']
    df_final[num_cols] = P['scaler'].transform(df_final[num_cols])

    # 5. Imputation (Numerical)
    miss_col_num = P['miss_col_num']
    if P['knn_imputer']:
        imputed_data = P['knn_imputer'].transform(df_final[miss_col_num])
        df_final[miss_col_num] = imputed_data

    # 6. Predict
    try:
        prediction_encoded = model.predict(df_final)
        prediction_label = P['le_medical'].inverse_transform(prediction_encoded)
        result = prediction_label[0]
        
        # Dynamic Styling
        if result == "Healthy":
            box_class = "prediction-box-success"
            icon = "🌟"
            title_text = "Good News! The analysis indicates:"
        else:
            box_class = "prediction-box-warning"
            icon = "⚠️"
            title_text = "Attention Required. Potential condition detected:"

        # Display Result using Custom HTML with Dynamic Class
        st.markdown(f"""
        <div class="{box_class}">
            <div class="prediction-title">{title_text}</div>
            <div class="prediction-result">{icon} {result}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Optional: Show probabilities if model supports it
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(df_final)
            classes = P['le_medical'].classes_
            
            st.markdown("<br><h3>Confidence Analysis</h3>", unsafe_allow_html=True)
            
            # Create a nice layout for metrics
            cols = st.columns(len(classes))
            
            # Simple bar chart using st.bar_chart or st.progress
            # Let's make a custom progress bar visual
            for i, p in enumerate(probs[0]):
                st.markdown(f"""
                <div style="margin-bottom: 10px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                        <span style="color: #e5e7eb; font-weight: 500;">{classes[i]}</span>
                        <span style="color: #9ca3af;">{p:.1%}</span>
                    </div>
                    <div style="width: 100%; background-color: #374151; border-radius: 9999px; height: 8px;">
                        <div style="width: {p*100}%; background: linear-gradient(90deg, #6366f1, #ec4899); height: 100%; border-radius: 9999px;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Prediction Error: {e}")
