import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import os
import base64

# Page Config
st.set_page_config(
    page_title="EDA & Analysis",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for Premium Design (Unified Design System)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;700;800&display=swap');
    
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
        50% { transform: translateY(-15px); }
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
        font-size: 1.8rem;
        margin-top: 2rem;
        border-bottom: 1px solid rgba(129, 140, 248, 0.2);
        padding-bottom: 10px;
    }
    
    /* Cards/Containers */
    .metric-card, .info-card {
        background-color: #111827; 
        border-radius: 16px;
        padding: 24px;
        border: 1px solid #374151;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover, .info-card:hover {
        transform: translateY(-5px);
        border-color: #6366f1;
        box-shadow: 0 10px 20px rgba(0,0,0,0.3);
    }
    
    .chart-container {
        background-color: #0f111a;
        padding: 20px;
        border-radius: 16px;
        margin-bottom: 20px;
        border: 1px solid #1e293b;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }

    /* Hero Section Specifics */
    .hero-container {
        background: rgba(255, 255, 255, 0.02); 
        padding: 30px;
        border-radius: 20px;
        text-align: left;
        border: 1px solid rgba(255,255,255,0.05);
        backdrop-filter: blur(5px);
    }
    
    .hero-title {
        font-weight: 800;
        margin: 0;
        background: linear-gradient(90deg, #4f46e5, #ec4899); 
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        text-shadow: 0 10px 30px rgba(79, 70, 229, 0.3);
    }
    
    .hero-subtitle {
        font-size: 1.1rem;
        color: #e5e7eb;
        margin-top: 10px;
        font-weight: 400;
        line-height: 1.6;
    }
    </style>
""", unsafe_allow_html=True)

# --- HERO SECTION ---
col1, col2 = st.columns([3, 2], gap="medium")

with col1:
    st.markdown("""
        <div class="animate-fade-in hero-container" style="margin-bottom: 20px;">
            <h1 class="hero-title" style="margin-bottom: 10px; text-align: left;">Exploratory Data Analysis</h1>
            <p class="hero-subtitle" style="margin-top: 10px;">
                In-depth insights into the medical dataset <br> 
                <span style="color: #a8c0ff; font-size: 1rem;">Feature relationships, distributions, and health metrics</span>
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

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv('dirty_v3_path.csv')
    return df

try:
    # 1. Data Loading & Handling
    df_raw = load_data()
    
    # Calculate Raw Metrics BEFORE cleaning (Fixing the 30,000 count issue)
    total_patients_raw = len(df_raw)
    total_features = len(df_raw.columns)
    
    # Cleaning for Visualization (replicating notebook logic)
    # The notebook drops 'random_notes' and 'noise_col'
    cols_to_drop = ['random_notes', 'noise_col']
    df_clean = df_raw.drop(columns=[c for c in cols_to_drop if c in df_raw.columns])
    
    # CAUTION: Notebook drops rows with NaN in 'Medical Condition' for analysis
    # We do this for the CHARTS, but keep the raw count for the METRIC card.
    df_viz = df_clean.dropna(subset=['Medical Condition'])
    
    # 2. Dataset Overview Metrics
    st.markdown("### 📋 Dataset Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card animate-fade-in">
            <h4 style="margin:0; color:#9ca3af;">Total Patients (Raw)</h4>
            <h2 style="margin:0; color:#fff;">{total_patients_raw:,}</h2>
            <p style="font-size: 0.8rem; color: #6b7280;">Including incomplete records</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card animate-fade-in" style="animation-delay: 0.1s;">
            <h4 style="margin:0; color:#9ca3af;">Features</h4>
            <h2 style="margin:0; color:#fff;">{total_features}</h2>
            <p style="font-size: 0.8rem; color: #6b7280;">Input variables</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card animate-fade-in" style="animation-delay: 0.2s;">
            <h4 style="margin:0; color:#9ca3af;">Target Classes</h4>
            <h2 style="margin:0; color:#fff;">{df_viz['Medical Condition'].nunique()}</h2>
            <p style="font-size: 0.8rem; color: #6b7280;">Unique Medical Conditions</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

    # 3. Missing Values Analysis
    st.markdown("### ⚠️ Data Quality & Missing Values")
    st.markdown("Overview of missing entries in the raw dataset before cleaning.")
    
    null_counts = df_raw.isnull().sum().reset_index()
    null_counts.columns = ['Feature', 'Missing Count']
    null_counts = null_counts[null_counts['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
    
    if not null_counts.empty:
        fig_null = px.bar(
            null_counts,
            x='Feature',
            y='Missing Count',
            text='Missing Count',
            color='Missing Count',
            color_continuous_scale='Reds',
            template='plotly_dark',
            title='Missing Values per Feature'
        )
        fig_null.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_null, use_container_width=True)
    else:
        st.success("No missing values found in the dataset!")

    # 4. Target Distribution
    st.markdown("### 🎯 Target Distribution")
    st.markdown("Proportion of patients across different medical conditions.")
    
    condition_counts = df_viz['Medical Condition'].value_counts().reset_index()
    condition_counts.columns = ['Condition', 'Count']
    
    # Pie Chart for Distribution
    fig_pie = px.pie(
        condition_counts, 
        values='Count', 
        names='Condition',
        hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Pastel,
        template='plotly_dark'
    )
    fig_pie.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_pie, use_container_width=True)

    # 5. Feature Correlations
    st.markdown("### 🔗 Feature Correlations")
    st.markdown("Heatmap showing the correlation between numerical features.")
    
    num_df = df_viz.select_dtypes(include=[np.number])
    if not num_df.empty:
        corr_matrix = num_df.corr()
        fig_corr = px.imshow(
            corr_matrix,
            text_auto='.2f',
            aspect="auto",
            color_continuous_scale='RdBu_r',
            origin='lower',
            template='plotly_dark'
        )
        fig_corr.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', height=600)
        st.plotly_chart(fig_corr, use_container_width=True)

    # 6. Age Distribution
    st.markdown("### 🎂 Age Demographics")
    st.markdown("Distribution of patient ages in the cleaned dataset.")
    
    fig_age = px.histogram(
        df_viz, 
        x="Age", 
        nbins=20, 
        color_discrete_sequence=['#6366f1'],
        template='plotly_dark'
    )
    fig_age.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', bargap=0.1)
    st.plotly_chart(fig_age, use_container_width=True)
    
    # 7. Key Features by Medical Condition (Boxplots)
    st.markdown("### 📊 Metrics by Medical Condition")
    st.markdown("Compare key health metrics across different conditions.")
    
    metrics_list = [col for col in ['Glucose', 'Blood Pressure', 'BMI', 'Cholesterol', 'Age'] if col in df_viz.columns]
    selected_metric = st.selectbox("Select Metric to Compare:", metrics_list)
    
    if selected_metric:
        fig_box = px.box(
            df_viz, 
            x="Medical Condition", 
            y=selected_metric, 
            color="Medical Condition",
            template='plotly_dark',
            notched=True # Shows confidence interval for median
        )
        fig_box.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

except Exception as e:
    st.error(f"Error loading data or generating charts: {e}")
    st.info("Please ensure 'dirty_v3_path.csv' is in the project root directory.")
