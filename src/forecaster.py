import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


FEATURES = ['day_of_week', 'month', 'quarter', 'day_of_month', 'is_weekend']


def train_forecast(df: pd.DataFrame, horizon: int, model_name: str):
    """
    Train a regression model on historical sales data and forecast
    the next N days.

    Args:
        df         : Preprocessed DataFrame with feature columns
        horizon    : Number of days to forecast
        model_name : "Linear Regression" or "Random Forest"

    Returns:
        predictions : DataFrame with future dates and predicted_sales
        mae         : Mean Absolute Error on training data
        r2          : R² score on training data
    """
    X = df[FEATURES]
    y = df['sales']

    # Select model
    if model_name == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        model = LinearRegression()

    # Train the model
    model.fit(X, y)

    # Evaluate on training data (in a real project, use train/test split)
    y_pred_train = model.predict(X)
    mae = mean_absolute_error(y, y_pred_train)
    r2 = r2_score(y, y_pred_train)

    # Build future dates
    last_date = df['date'].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon
    )

    # Create feature DataFrame for future dates
    future_df = pd.DataFrame({'date': future_dates})
    future_df['day_of_week'] = future_df['date'].dt.dayofweek
    future_df['month'] = future_df['date'].dt.month
    future_df['quarter'] = future_df['date'].dt.quarter
    future_df['day_of_month'] = future_df['date'].dt.day
    future_df['is_weekend'] = future_df['day_of_week'].isin([5, 6]).astype(int)

    # Predict future sales
    future_df['predicted_sales'] = model.predict(future_df[FEATURES])

    # Clip negative predictions (sales can't be negative)
    future_df['predicted_sales'] = future_df['predicted_sales'].clip(lower=0)

    return future_df, mae, r2
