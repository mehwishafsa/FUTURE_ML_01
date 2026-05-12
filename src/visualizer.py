import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


def plot_forecast(df: pd.DataFrame, predictions: pd.DataFrame):
    """
    Plot historical sales + future forecast as a combined line chart.
    """
    fig = go.Figure()

    # Historical sales line
    fig.add_trace(go.Scatter(
        x=df['date'],
        y=df['sales'],
        mode='lines',
        name='Historical Sales',
        line=dict(color='#0ea5e9', width=2)
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=predictions['date'],
        y=predictions['predicted_sales'],
        mode='lines',
        name='Forecast',
        line=dict(color='#f97316', width=2, dash='dash')
    ))

    fig.update_layout(
        title='Sales Forecast',
        xaxis_title='Date',
        yaxis_title='Sales ($)',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )

    return fig


def plot_seasonality(df: pd.DataFrame):
    """
    Plot average sales by day of week to show weekly seasonality.
    """
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    daily_avg = df.groupby('day_of_week')['sales'].mean().reset_index()
    daily_avg['day_name'] = daily_avg['day_of_week'].apply(lambda x: day_names[x])

    fig = px.bar(
        daily_avg,
        x='day_name',
        y='sales',
        title='Average Sales by Day of Week',
        labels={'sales': 'Avg Sales ($)', 'day_name': 'Day'},
        color='sales',
        color_continuous_scale='Blues'
    )

    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )

    return fig
