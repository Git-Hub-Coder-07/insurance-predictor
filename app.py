import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Page Config
st.set_page_config(page_title="Insurance Predictor", page_icon="🏥", layout="wide")

# Custom Styling (Kept as requested)
st.markdown("""
    <style>
    .main { background-color: #f0f2f6; }
    .stButton>button {
        width: 100%;
        border-radius: 20px;
        height: 3em;
        background-color: #012169;
        color: white;
        border: none;
    }
    .stButton>button:hover { background-color: #0056b3; color: white; }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        data_assets = pickle.load(f)
    return model, data_assets

try:
    model, data_assets = load_assets()

    # --- SIDEBAR ---
    st.sidebar.title("⚙️ User Configuration")
    age = st.sidebar.slider("Age", 18, 100, 25)
    sex = st.sidebar.selectbox("Gender", data_assets['sex_list'])
    bmi = st.sidebar.slider("BMI", 15.0, 50.0, 25.0)
    children = st.sidebar.selectbox("Children", [0, 1, 2, 3, 4, 5])
    smoker = st.sidebar.selectbox("Smoker", data_assets['smoker_list'])
    region = st.sidebar.selectbox("Region", data_assets['region_list'])

    # --- MAIN CONTENT ---
    st.title("🏥 Insurance Charge Forecaster")
    st.markdown("Use this tool to predict your annual medical insurance costs.")

    col1, col2, col3 = st.columns([2, 1, 2])
    with col1:
        st.subheader("👤 User Profile")
        st.write(f"**Age:** {age} | **Gender:** {sex}")
        st.write(f"**BMI:** {bmi} | **Children:** {children}")
    with col2:
        st.markdown("<h2 style='text-align: center; padding-top: 30px;'>&</h2>", unsafe_allow_html=True)
    with col3:
        st.subheader("📋 Status")
        st.write(f"**Smoker:** {smoker}")
        st.write(f"**Region:** {region}")

    st.markdown("---")

    if st.button("✨ Calculate Expected Charges"):
        with st.spinner('Running Analysis...'):
            # Encode inputs
            sex_enc = data_assets['le_sex'].transform([sex])[0]
            smoker_enc = data_assets['le_smoker'].transform([smoker])[0]
            region_enc = data_assets['le_region'].transform([region])[0]

            # Predict
            input_features = np.array([[age, sex_enc, bmi, children, smoker_enc, region_enc]])
            prediction = model.predict(input_features)[0]
            
            st.balloons()
            st.markdown(f"""
                <div class="metric-card">
                    <p style="font-size: 1.2rem; color: #666;">Predicted Insurance Charge</p>
                    <h1 style="color: #012169;">${int(prediction):,}</h1>
                </div>
                """, unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error: {e}. Please ensure 'model.pkl' and 'encoders.pkl' exist.")