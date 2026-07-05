import streamlit as st
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    :root {
        --bg-primary: #0f0f1a;
        --bg-card: rgba(255,255,255,0.04);
        --bg-card-hover: rgba(255,255,255,0.07);
        --accent: #6c63ff;
        --accent-light: #a78bfa;
        --accent-glow: rgba(108,99,255,0.35);
        --text-primary: #f0f0f5;
        --text-secondary: #9ca3af;
        --border: rgba(255,255,255,0.08);
    }
    .stApp {
        background: linear-gradient(160deg, #0f0f1a 0%, #1a1a2e 40%, #16213e 100%);
        font-family: 'Inter', sans-serif;
    }
    .main-header {
        text-align: center;
        padding: 1rem 1rem 0.3rem;
    }
    .main-header h1 {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6c63ff 0%, #a78bfa 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
        letter-spacing: -0.02em;
    }
    .main-header p {
        color: var(--text-secondary);
        font-size: 1.05rem;
        font-weight: 300;
    }
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--accent), transparent);
        margin: 0.3rem auto 0.8rem;
        max-width: 600px;
        border-radius: 2px;
    }
    .section-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .section-title .icon { font-size: 1.3rem; }
    .card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.8rem;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
    }
    .result-box {
        background: linear-gradient(135deg, rgba(108,99,255,0.12) 0%, rgba(52,211,153,0.10) 100%);
        border: 1px solid rgba(108,99,255,0.25);
        border-radius: 20px;
        padding: 2.5rem 2rem;
        text-align: center;
        animation: fadeInUp 0.6s ease-out;
        box-shadow: 0 0 40px var(--accent-glow), 0 0 80px rgba(52,211,153,0.08);
    }
    .result-box .label {
        font-size: 0.95rem; font-weight: 500;
        color: var(--text-secondary);
        text-transform: uppercase; letter-spacing: 0.12em;
        margin-bottom: 0.5rem;
    }
    .result-box .price {
        font-size: 3.2rem; font-weight: 800;
        background: linear-gradient(135deg, #34d399 0%, #6c63ff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0.3rem 0;
    }
    .result-box .subtitle {
        font-size: 0.85rem;
        color: var(--text-secondary);
        font-weight: 300;
    }
    .waiting-box {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 3rem 2rem;
        text-align: center;
    }
    .waiting-box .emoji { font-size: 3rem; margin-bottom: 0.8rem; animation: pulse 2s infinite; }
    .waiting-box .text { color: var(--text-secondary); font-size: 1rem; font-weight: 300; }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulse {
        0%, 100% { transform: scale(1); }
        50%      { transform: scale(1.15); }
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #6c63ff 0%, #a78bfa 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.85rem 2rem !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: 0.02em !important;
        cursor: pointer !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 20px var(--accent-glow) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px var(--accent-glow) !important;
    }
    .stButton > button:active { transform: translateY(0px) !important; }
    .stSelectbox > div > div,
    .stNumberInput > div > div > input {
        background-color: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stSelectbox label,
    .stNumberInput label {
        color: var(--text-secondary) !important;
        font-weight: 500 !important;
        font-size: 0.9rem !important;
    }
    .footer {
        text-align: center;
        padding: 2rem 0 1rem;
        color: var(--text-secondary);
        font-size: 0.8rem;
        font-weight: 300;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 0 !important;
    }
    .section-divider {
        height: 1px;
        background: var(--border);
        margin: 0.4rem 0;
    }
    .spec-chips {
        display: flex; flex-wrap: wrap;
        gap: 0.5rem; margin-top: 1rem;
        justify-content: center;
    }
    .spec-chip {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 20px;
        padding: 0.35rem 0.9rem;
        font-size: 0.78rem;
        color: var(--text-secondary);
        font-weight: 400;
    }
</style>
""", unsafe_allow_html=True)

# ─── Load Data ──────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
        with open("pipe.pkl", "rb") as f:
            pipe = pickle.load(f)
    with open("df.pkl", "rb") as f:
        df = pickle.load(f)
    return pipe, df

pipe, df = load_model()

# ─── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>💻 Laptop Price Predictor</h1>
    <p>Get an accurate price estimate by configuring your ideal laptop specifications</p>
</div>
<div class="gradient-divider"></div>
""", unsafe_allow_html=True)

# ─── Input Form ─────────────────────────────────────────────────────────────────
col_left, col_spacer, col_right = st.columns([5, 0.5, 4])

with col_left:
    # Brand & Type
    st.markdown('<div class="section-title"><span class="icon">🏷️</span> Brand & Type</div>', unsafe_allow_html=True)
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        company = st.selectbox("Brand", sorted(df["Company"].unique()), index=sorted(df["Company"].unique()).index("Dell"))
    with r1c2:
        type_name = st.selectbox("Type", sorted(df["TypeName"].unique()), index=sorted(df["TypeName"].unique()).index("Notebook"))
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Display
    st.markdown('<div class="section-title"><span class="icon">🖥️</span> Display</div>', unsafe_allow_html=True)
    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        touchscreen = st.selectbox("Touchscreen", ["No", "Yes"])
    with r2c2:
        ips = st.selectbox("IPS Panel", ["No", "Yes"])
    with r2c3:
        screen_size = st.number_input("Screen Size (inches)", min_value=10.0, max_value=18.0, value=15.6, step=0.1)
    r2c4, r2c5 = st.columns(2)
    with r2c4:
        resolution = st.selectbox("Resolution", [
            "1920x1080", "1366x768", "1600x900", "3840x2160",
            "3200x1800", "2880x1800", "2560x1600", "2560x1440", "2304x1440",
        ])
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Performance
    st.markdown('<div class="section-title"><span class="icon">⚡</span> Performance</div>', unsafe_allow_html=True)
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        cpu = st.selectbox("CPU Brand", sorted(df["Cpu brand"].unique()), index=sorted(df["Cpu brand"].unique()).index("Intel Core i5"))
    with r3c2:
        gpu = st.selectbox("GPU Brand", sorted(df["Gpu brand"].unique()), index=sorted(df["Gpu brand"].unique()).index("Intel"))
    r3c3, r3c4 = st.columns(2)
    with r3c3:
        ram = st.selectbox("RAM (GB)", sorted(df["Ram"].unique()), index=sorted(df["Ram"].unique()).index(8))
    with r3c4:
        weight = st.number_input("Weight (kg)", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Storage & OS
    st.markdown('<div class="section-title"><span class="icon">💾</span> Storage & OS</div>', unsafe_allow_html=True)
    r4c1, r4c2, r4c3 = st.columns(3)
    with r4c1:
        hdd = st.selectbox("HDD (GB)", sorted(df["HDD"].unique()), index=sorted(df["HDD"].unique()).index(0))
    with r4c2:
        ssd = st.selectbox("SSD (GB)", sorted(df["SSD"].unique()), index=sorted(df["SSD"].unique()).index(256))
    with r4c3:
        os_type = st.selectbox("Operating System", sorted(df["os"].unique()), index=sorted(df["os"].unique()).index("Windows"))

    # Predict Button
    predict_btn = st.button("🔮  Predict Price", use_container_width=True)

# ─── Result Panel ───────────────────────────────────────────────────────────────
with col_right:
    if predict_btn:
        touchscreen_val = 1 if touchscreen == "Yes" else 0
        ips_val = 1 if ips == "Yes" else 0

        # Calculate PPI from resolution and screen size
        x_res, y_res = map(int, resolution.split("x"))
        ppi = ((x_res ** 2 + y_res ** 2) ** 0.5) / screen_size

        # Build query — use DataFrame with the original training columns
        query_cols = [
            "Company", "TypeName", "Ram", "Weight", "Touchscreen", "Ips",
            "ppi", "Cpu brand", "HDD", "SSD", "Gpu brand", "os"
        ]
        query = pd.DataFrame([[
            company, type_name, ram, weight, touchscreen_val,
            ips_val, ppi, cpu, hdd, ssd, gpu, os_type
        ]], columns=query_cols)

        # Predict — model was trained on log(price)
        predicted_price = int(np.exp(pipe.predict(query)[0]))
        price_display = f"₹{predicted_price:,}"

        spec_chips = f"""
        <div class="spec-chips">
            <span class="spec-chip">🏷️ {company}</span>
            <span class="spec-chip">📋 {type_name}</span>
            <span class="spec-chip">🧠 {ram} GB RAM</span>
            <span class="spec-chip">💻 {cpu}</span>
            <span class="spec-chip">🎮 {gpu}</span>
            <span class="spec-chip">💾 {ssd} GB SSD</span>
            <span class="spec-chip">📀 {hdd} GB HDD</span>
            <span class="spec-chip">🖥️ {resolution}</span>
            <span class="spec-chip">🖱️ {'Touch' if touchscreen_val else 'Non-Touch'}</span>
            <span class="spec-chip">⚖️ {weight} kg</span>
            <span class="spec-chip">🪟 {os_type}</span>
        </div>
        """

        st.markdown(f"""
        <div class="result-box">
            <div class="label">Estimated Price</div>
            <div class="price">{price_display}</div>
            <div class="subtitle">Based on current market data & specifications</div>
            {spec_chips}
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="card" style="margin-top:1.2rem; padding:1.2rem 1.5rem;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <div style="color:var(--text-secondary); font-size:0.8rem; text-transform:uppercase; letter-spacing:0.1em;">Resolution</div>
                    <div style="color:var(--text-primary); font-weight:600; font-size:1rem;">{resolution}</div>
                </div>
                <div>
                    <div style="color:var(--text-secondary); font-size:0.8rem; text-transform:uppercase; letter-spacing:0.1em;">PPI</div>
                    <div style="color:var(--text-primary); font-weight:600; font-size:1rem;">{ppi:.1f}</div>
                </div>
                <div>
                    <div style="color:var(--text-secondary); font-size:0.8rem; text-transform:uppercase; letter-spacing:0.1em;">Screen</div>
                    <div style="color:var(--text-primary); font-weight:600; font-size:1rem;">{screen_size}"</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="waiting-box">
            <div class="emoji">💻</div>
            <div class="text">Configure your laptop specs on the left<br>and hit <strong>Predict Price</strong> to get started</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="card" style="margin-top:1.5rem; padding:1.4rem 1.6rem;">
            <div style="color:var(--text-primary); font-weight:600; margin-bottom:0.8rem;">💡 How it works</div>
            <div style="color:var(--text-secondary); font-size:0.88rem; line-height:1.7;">
                1. Select your preferred <strong>brand, type</strong>, and <strong>display</strong> options<br>
                2. Choose <strong>processor, GPU, RAM</strong>, and <strong>storage</strong> configuration<br>
                3. Pick your <strong>operating system</strong> and enter the <strong>weight</strong><br>
                4. Click <strong>Predict Price</strong> to get an ML-powered estimate
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit &amp; Machine Learning &nbsp;|&nbsp; Model: Random Forest Regressor
</div>
""", unsafe_allow_html=True)