import pandas as pd
import plotly.express as px

# Example DataFrame with time and price data
data = {
    'time': pd.date_range(start='2023-01-01', periods=100, freq='D'),
    'price': (pd.Series(range(100)) * 0.1).cumsum()  # Simulated price data
}

df = pd.DataFrame(data)

# Create an interactive line plot
fig = px.line(df, x='time', y='price', title='Time vs Price',
              labels={'time': 'Time', 'price': 'Price'},
              template='plotly_dark')

# Add interactivity: hover data, zoom, pan, etc.
fig.update_traces(mode='lines+markers', marker=dict(size=8))
fig.update_layout(
    xaxis_title='Time',
    yaxis_title='Price',
    hovermode='x unified'
)

# Show the plot
fig.show()
fig.write_html("time_vs_price_plot.html")
