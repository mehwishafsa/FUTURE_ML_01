import pandas as pd


def load_data(file) -> pd.DataFrame:
    """
    Load sales data from an uploaded CSV file.
    Validates that required columns exist.
    Returns a DataFrame or None if invalid.
    """
    try:
        df = pd.read_csv(file)
        df.columns = df.columns.str.lower().str.strip()

        # Check for required columns
        if 'date' not in df.columns or 'sales' not in df.columns:
            return None

        return df

    except Exception:
        return None
