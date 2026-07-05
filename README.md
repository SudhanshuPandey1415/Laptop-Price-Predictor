# 💻 Laptop Price Predictor

An ML-powered web application that predicts laptop prices based on hardware specifications. Built with **Streamlit** and a **Random Forest Regressor** model trained on 1,300+ laptop configurations.

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.58-FF4B4B?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikit-learn)

## 🚀 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)

## ✨ Features

- **12 configurable specs**: Brand, Type, RAM, Weight, Touchscreen, IPS, Resolution, CPU, GPU, HDD, SSD, OS
- **Instant predictions**: ML model returns estimated price in Indian Rupees (₹)
- **Premium dark UI**: Gradient backgrounds, glassmorphism cards, smooth animations
- **Spec summary chips**: Visual breakdown of your selected configuration

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend  | Streamlit  |
| ML Model  | Random Forest Regressor (scikit-learn) |
| Data      | 1,302 laptop configurations |
| Language  | Python 3.10 |

## 📦 Installation

```bash
# Clone the repo
git clone https://github.com/<your-username>/laptop-price-predictor.git
cd laptop-price-predictor

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## 🌐 Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"** → select your repo → set `app.py` as the main file
4. Click **Deploy** — done!

## 📁 Project Structure

```
laptop-price-predictor/
├── app.py               # Streamlit application
├── pipe.pkl             # Trained ML pipeline (ColumnTransformer + RandomForest)
├── df.pkl               # Dataset for dropdown options
├── requirements.txt     # Python dependencies
├── .gitignore           # Git ignore rules
└── README.md            # This file
```

## 🤖 Model Details

- **Algorithm**: Random Forest Regressor
- **Pipeline**: OneHotEncoder (categorical features) → RandomForestRegressor
- **Target**: `log(Price)` — predictions are converted back with `exp()`
- **Features**: Company, TypeName, RAM, Weight, Touchscreen, IPS, PPI, CPU brand, HDD, SSD, GPU brand, OS

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
