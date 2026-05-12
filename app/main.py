import streamlit as st
import pandas as pd
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_data
from src.preprocessor import preprocess
from src.forecaster import train_forecast
from src.visualizer import plot_forecast, plot_seasonality

st.set_page_config(page_title="Sales Forecast AI", page_icon="📈", layout="wide")

st.title("📈 AI Sales & Demand Forecasting System")
st.markdown("Upload your sales CSV and get AI-powered forecasts, trend analysis, and business insights.")

with st.sidebar:
    st.header("⚙️ Configuration")
    uploaded = st.file_uploader("Upload Sales CSV", type=["csv"])
    forecast_days = st.slider("Forecast horizon (days)", 7, 90, 30)
    model_type = st.selectbox("Forecasting Model", ["Linear Regression", "Random Forest"])
    st.markdown("---")
    st.markdown("**Expected CSV columns:**")
    st.markdown("- `date` (YYYY-MM-DD)")
    st.markdown("- `sales` (numeric)")
    st.markdown("- `product` (optional)")

if uploaded:
    df_raw = load_data(uploaded)
    if df_raw is None:
        st.error("❌ Could not load file. Please check the CSV format.")
    else:
        df = preprocess(df_raw)

        st.subheader("📊 Business Overview")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", len(df))
        col2.metric("Avg Daily Sales", f"${df['sales'].mean():,.0f}")
        col3.metric("Peak Sales", f"${df['sales'].max():,.0f}")
        col4.metric("Date Range", f"{df['date'].min().date()} → {df['date'].max().date()}")

        st.markdown("---")
        st.subheader(f"🔮 {forecast_days}-Day Forecast ({model_type})")
        predictions, mae, r2 = train_forecast(df, forecast_days, model_type)
        fig = plot_forecast(df, predictions)
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        col_a.metric("Model MAE", f"${mae:,.0f}")
        col_b.metric("R² Score", f"{r2:.2f}")

        st.markdown("---")
        st.subheader("📅 Seasonality Analysis")
        fig2 = plot_seasonality(df)
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("💡 AI Business Recommendations")
        trend = predictions['predicted_sales'].iloc[-1] - predictions['predicted_sales'].iloc[0]
        if trend > 0:
            st.success(f"📈 Positive trend detected. Sales projected to grow by ${trend:,.0f} over {forecast_days} days. Consider increasing inventory.")
        else:
            st.warning(f"📉 Declining trend. Sales may drop by ${abs(trend):,.0f}. Review pricing or run promotions.")

        weekend_avg = df[df['is_weekend'] == 1]['sales'].mean()
        weekday_avg = df[df['is_weekend'] == 0]['sales'].mean()
        if weekend_avg > weekday_avg:
            st.info(f"🛒 Weekend sales (${weekend_avg:,.0f}) outperform weekdays (${weekday_avg:,.0f}). Boost weekend marketing.")
        else:
            st.info(f"💼 Weekday sales are stronger. Focus B2B campaigns mid-week.")

        st.markdown("---")
        csv = predictions.to_csv(index=False)
        st.download_button("⬇️ Download Forecast CSV", csv, "forecast.csv", "text/csv")
else:
    st.info("👈 Upload a sales CSV from the sidebar to get started.")
    st.markdown("### 📥 Sample data format")
    sample = pd.DataFrame({
        'date': ['2024-01-01', '2024-01-02', '2024-01-03'],
        'sales': [1200, 1350, 980],
        'product': ['Electronics', 'Electronics', 'Clothing']
    })
    st.dataframe(sample)
