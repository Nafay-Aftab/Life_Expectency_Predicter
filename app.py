import streamlit as st
import tensorflow as tf
import joblib
import numpy as np
import pandas as pd
import time

# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------
st.set_page_config(
    page_title="Life Expectancy Pro | AI Analytics",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# 2. PROFESSIONAL STYLES
# ---------------------------------
st.markdown("""
    <style>
    /* GLOBAL FONT */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* CLEANER PADDING */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 5rem;
    }

    /* --- HERO RESULT CARD --- */
    div.result-card {
        background-color: var(--secondary-background-color);
        border: 1px solid var(--primary-color);
        border-radius: 12px;
        padding: 40px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        animation: fadeIn 0.5s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .result-metric {
        color: var(--primary-color);
        font-size: 5.5rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .result-unit {
        color: var(--text-color);
        font-size: 2rem;
        font-weight: 500;
        opacity: 0.8;
    }
    .result-badge {
        background-color: var(--background-color);
        color: var(--text-color);
        border: 1px solid var(--primary-color);
        padding: 5px 15px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        opacity: 0.9;
        margin: 0 5px;
    }

    /* SIDEBAR STYLING */
    [data-testid="stSidebar"] {
        border-right: 1px solid var(--secondary-background-color);
    }

    /* HIDE STREAMLIT MENU BUT KEEP SIDEBAR NAV */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# ---------------------------------
# 3. ROBUST ARTIFACT LOADING
# ---------------------------------
@st.cache_resource(show_spinner="Loading AI Engine...")
def load_engine():
    try:
        model = tf.keras.models.load_model("artifacts/lifeexp_final_model.keras")
        artifacts = joblib.load("artifacts/preprocessing_artifacts.joblib")
        return model, artifacts
    except Exception as e:
        st.error(f"🚨 Critical Error: Failed to initialize AI engine. ({e})")
        st.stop()

model, artifacts = load_engine()
scaler = artifacts["scaler"]
status_map = artifacts["status_map"]
country2idx = artifacts["country2idx"]
unknown_country_idx = artifacts["unknown_country_idx"]
numeric_features = artifacts["numeric_features"]

# ---------------------------------
# 4. CONFIG & GLOSSARY DATA
# ---------------------------------
FEATURE_CONFIG = {
    "Year": {"min": 2000, "max": 2040, "default": 2015, "step": 1, "format": "%d", "icon": "📅"},
    "Population": {"min": 1000, "max": 2000000000, "default": 10000000, "step": 100000, "format": "%d", "icon": "👥"},
    "Infant deaths": {"min": 0, "max": 1000, "default": 20, "step": 1, "format": "%d", "icon": "👶"},
    "Under-five deaths": {"min": 0, "max": 1500, "default": 30, "step": 1, "format": "%d", "icon": "🧸"},
    "Adult Mortality": {"min": 0, "max": 1000, "default": 150, "step": 1, "format": "%d", "icon": "🏥"},
    "Hepatitis B": {"min": 0, "max": 100, "default": 85, "step": 1, "format": "%d", "icon": "💉"},
    "Measles": {"min": 0, "max": 100000, "default": 100, "step": 10, "format": "%d", "icon": "🦠"},
    "BMI": {"min": 1.0, "max": 100.0, "default": 40.0, "step": 0.1, "format": "%.1f", "icon": "⚖️"},
    "Polio": {"min": 0, "max": 100, "default": 85, "step": 1, "format": "%d", "icon": "💊"},
    "Diphtheria": {"min": 0, "max": 100, "default": 85, "step": 1, "format": "%d", "icon": "🛡️"},
    "HIV/AIDS": {"min": 0.0, "max": 60.0, "default": 0.1, "step": 0.1, "format": "%.1f", "icon": "🎗️"},
    "GDP": {"min": 0.0, "max": 150000.0, "default": 5000.0, "step": 100.0, "format": "%.2f", "icon": "💰"},
    "percentage expenditure": {"min": 0.0, "max": 20000.0, "default": 500.0, "step": 10.0, "format": "%.2f", "icon": "💸"},
    "Total expenditure": {"min": 0.0, "max": 20.0, "default": 6.0, "step": 0.1, "format": "%.2f", "icon": "🧾"},
    "Thinness 1-19 years": {"min": 0.0, "max": 30.0, "default": 5.0, "step": 0.1, "format": "%.1f", "icon": "📏"},
    "Thinness 5-9 years": {"min": 0.0, "max": 30.0, "default": 5.0, "step": 0.1, "format": "%.1f", "icon": "📏"},
    "Income composition of resources": {"min": 0.0, "max": 1.0, "default": 0.6, "step": 0.01, "format": "%.3f", "icon": "📊"},
    "Schooling": {"min": 0.0, "max": 30.0, "default": 12.0, "step": 0.1, "format": "%.1f", "icon": "🎓"},
    "Alcohol": {"min": 0.0, "max": 30.0, "default": 5.0, "step": 0.1, "format": "%.2f", "icon": "🍷"},
}

GLOSSARY_DATA = [
    {"Feature": "Adult Mortality", "Description": "Probability of dying between 15 and 60 years per 1000 population."},
    {"Feature": "Infant deaths", "Description": "Number of Infant Deaths per 1000 population."},
    {"Feature": "Alcohol", "Description": "Per capita (15+) consumption (in litres of pure alcohol)."},
    {"Feature": "Percentage expenditure", "Description": "Expenditure on health as a percentage of GDP per capita (%)."},
    {"Feature": "Hepatitis B", "Description": "Hepatitis B (HepB) immunization coverage among 1-year-olds (%)."},
    {"Feature": "Measles", "Description": "Number of reported Measles cases per 1000 population."},
    {"Feature": "BMI", "Description": "Average Body Mass Index of entire population."},
    {"Feature": "Under-five deaths", "Description": "Number of under-five deaths per 1000 population."},
    {"Feature": "Polio", "Description": "Polio (Pol3) immunization coverage among 1-year-olds (%)."},
    {"Feature": "Total expenditure", "Description": "Govt. expenditure on health as a % of total govt. expenditure."},
    {"Feature": "Diphtheria", "Description": "DTP3 immunization coverage among 1-year-olds (%)."},
    {"Feature": "HIV/AIDS", "Description": "Deaths per 1000 live births due to HIV/AIDS (0-4 years)."},
    {"Feature": "GDP", "Description": "Gross Domestic Product per capita (in USD)."},
    {"Feature": "Population", "Description": "Total population of the country."},
    {"Feature": "Thinness 1-19 years", "Description": "Prevalence of thinness among children/adolescents aged 10 to 19 (%)."},
    {"Feature": "Thinness 5-9 years", "Description": "Prevalence of thinness among children aged 5 to 9 (%)."},
    {"Feature": "Income composition", "Description": "Human Development Index in terms of income resources (0 to 1)."},
    {"Feature": "Schooling", "Description": "Number of years of schooling."}
]

def get_clean_feature_name(f_name):
    base = f_name.replace("_log", "")
    for k, v in FEATURE_CONFIG.items():
        if base.lower().replace(" ", "").replace("_","") == k.lower().replace(" ", "").replace("_",""):
            return k, v
    return base, {"min": 0.0, "max": 999999.0, "default": 0.0, "step": 1.0, "format": "%.2f", "icon": "🔧"}

# ---------------------------------
# 5. SIDEBAR INTERFACE
# ---------------------------------
with st.sidebar:
    st.header("🌍 Regional Settings")
    countries = sorted(country2idx.keys())
    default_ix = countries.index('United States of America') if 'United States of America' in countries else 0
    in_country = st.selectbox("Select Nation", options=countries, index=default_ix)
    in_status = st.radio("Development Status", options=sorted(status_map.keys()), horizontal=True)
    st.markdown("---")
    st.header("📊 Demographic Data")

    user_inputs = {}

    # Type-enforced input renderer to prevent UI warnings
    def render_input(key, cfg, label):
        val_type = int if cfg['format'] == "%d" else float
        return st.number_input(
            label,
            min_value=val_type(cfg['min']),
            max_value=val_type(cfg['max']),
            value=val_type(cfg['default']),
            step=val_type(cfg['step']),
            format=cfg['format'],
            key=key
        )

    with st.expander("🏥 Health & Mortality Metrics", expanded=True):
        for f in numeric_features:
            name, cfg = get_clean_feature_name(f)
            if cfg['icon'] in ['👶', '🧸', '🏥', '💉', '🦠', '💊', '🛡️', '🎗️', '📏']:
                 user_inputs[f] = render_input(f, cfg, f"{cfg['icon']} {name}")

    with st.expander("💰 Economic & Social Metrics"):
        for f in numeric_features:
             name, cfg = get_clean_feature_name(f)
             if cfg['icon'] in ['💰', '💸', '🧾', '📊', '🎓', '🍷', '⚖️', '📅', '👥']:
                  user_inputs[f] = render_input(f, cfg, f"{cfg['icon']} {name}")

# ---------------------------------
# 6. MAIN APP INTERFACE
# ---------------------------------
st.title("🧬 Life Expectancy Pro")
st.markdown("### **AI-Powered Demographic Forecasting**")
st.markdown("Use the sidebar to input regional and socio-economic parameters. Our deep learning model will generate a precise life expectancy forecast.")

# --- GLOSSARY EXPANDER ---
with st.expander("📚 Feature Glossary & Definitions"):
    st.markdown("Quick reference for the input parameters used in this model.")
    df_glossary = pd.DataFrame(GLOSSARY_DATA)
    st.dataframe(
        df_glossary, 
        use_container_width=True, 
        hide_index=True, 
        column_config={
            "Feature": st.column_config.TextColumn("Metric Name", width="medium"),
            "Description": st.column_config.TextColumn("Official Definition", width="large")
        }
    )

st.divider()

# --- MAIN ACTION ---
if st.button("✨ Generate Forecast Model", type="primary", use_container_width=True):
    with st.spinner("🔍 Analyzing demographic patterns..."):
        time.sleep(0.5)
        try:
            processed_numerics = [np.log1p(max(0, user_inputs[f])) if f.endswith("_log") else user_inputs[f] for f in numeric_features]
            X_num = scaler.transform(np.array(processed_numerics).reshape(1, -1))
            X_cat_country = np.array([country2idx.get(in_country, unknown_country_idx)]).reshape(1,1)
            X_cat_status = np.array([status_map.get(in_status, 0)]).reshape(1,1).astype(np.float32)

            prediction = model.predict({"numeric_input": X_num, "country_input": X_cat_country, "status_input": X_cat_status}, verbose=0)
            final_result = np.clip(prediction[0][0], 0, 100)

            st.markdown(f"""
                <div class="result-card">
                    <div style="opacity: 0.7; font-weight: 600; margin-bottom: 10px; letter-spacing: 1px;">FORECASTED LIFE EXPECTANCY</div>
                    <div class="result-metric">{final_result:.1f}<span class="result-unit"> years</span></div>
                    <div style="margin-top: 25px;">
                        <span class="result-badge">🏳️ {in_country}</span>
                        <span class="result-badge">📈 {in_status}</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        except Exception as e:
            st.error(f"An error occurred: {e}")
else:
    st.info("👈 **Ready to begin?** Update the parameters in the sidebar and click 'Generate Forecast Model'.")