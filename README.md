# 📈 AI Sales & Demand Forecasting System

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![License](https://img.shields.io/badge/license-MIT-green)

> **An end-to-end ML-powered business forecasting dashboard** — upload your sales data, get trend analysis, seasonal decomposition, and multi-day predictions instantly.

---

## ✨ Features

- 📊 Interactive demand forecasting (7–90 day horizon)
- 🔍 Seasonal & weekly pattern analysis
- 🤖 Linear Regression + Random Forest models
- 📈 Business KPI dashboard with Plotly charts
- 📥 CSV upload with automatic data validation
- 💡 AI-generated business recommendations
- ⬇️ Download forecast as CSV

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/mehwishafsa/FUTURE_ML_01
cd FUTURE_ML_01

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate      # Mac/Linux
.\venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app/main.py
```

App opens at: **http://localhost:8501**

Use the sample data in `/data/sample_sales.csv` to test immediately.

---

## 🗂 Project Structure

```
FUTURE_ML_01/
├── app/
│   └── main.py              # Streamlit dashboard
├── src/
│   ├── data_loader.py       # CSV loading & validation
│   ├── preprocessor.py      # Data cleaning & feature engineering
│   ├── forecaster.py        # ML model training & prediction
│   └── visualizer.py        # Plotly chart generation
├── data/
│   └── sample_sales.csv     # Sample dataset
├── models/                  # Saved models (auto-generated)
├── tests/                   # Unit tests
├── requirements.txt
└── README.md
```

---

## 🏗 Architecture

```
User CSV → data_loader.py → preprocessor.py → forecaster.py → visualizer.py → Streamlit UI
```

---

## 🔮 Future Improvements

- Facebook Prophet for seasonality-aware forecasting
- LSTM neural network for sequential patterns
- Multi-product forecasting with segmentation
- REST API endpoint for ERP integrations
- Power BI / Tableau export connector

---

## 📄 License

MIT License — see [LICENSE](LICENSE)
