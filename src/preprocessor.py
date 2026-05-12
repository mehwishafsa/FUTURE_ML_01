import pandas as pd
import numpy as np


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare raw sales data for forecasting.

    Steps:
    - Parse dates
    - Fill missing sales values using linear interpolation
    - Remove outliers beyond 3 standard deviations
    - Engineer time-based features for the model
    """
    df = df.copy()

    # Parse the date column
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)

    # Fill missing sales values using linear interpolation
    # (better than mean fill — preserves time-based trends)
    df['sales'] = pd.to_numeric(df['sales'], errors='coerce')
    df['sales'] = df['sales'].interpolate(method='linear').fillna(df['sales'].mean())

    # Remove outliers (values beyond 3 standard deviations from mean)
    mean = df['sales'].mean()
    std = df['sales'].std()
    df = df[abs(df['sales'] - mean) < 3 * std].reset_index(drop=True)

    # --- Feature Engineering ---
    # These date-derived features help the model understand seasonality
    df['day_of_week'] = df['date'].dt.dayofweek       # 0=Monday, 6=Sunday
    df['month'] = df['date'].dt.month                  # 1–12
    df['quarter'] = df['date'].dt.quarter              # 1–4
    df['day_of_month'] = df['date'].dt.day             # 1–31
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)  # 1 if weekend

    return df
