from flask import Flask, render_template
from pyngrok import ngrok
import pandas as pd
import numpy as np  # Import numpy directly

import plotly.express as px
import plotly.graph_objs as go
from datetime import datetime

app = Flask(__name__)

# Start ngrok when the app starts
public_url = ngrok.connect(5000).public_url
print(f" * ngrok tunnel: {public_url}")

# Sample DataFrame with time and signal data
data = {
    'time': pd.date_range(start='2023-01-01', periods=100, freq='D'),
    'signal': np.random.randn(100).cumsum()
}
df = pd.DataFrame(data)


@app.route('/')
def index():
    # Create the plot
    fig = px.line(df, x='time', y='signal', title='Dynamic Signal Plot')

    # Convert the plot to HTML
    plot_html = fig.to_html(full_html=False)

    # Render the HTML template with the plot
    return render_template('index.html', plot_html=plot_html)


if __name__ == '__main__':
    # Run the Flask app on your IP address
    app.run(host='0.0.0.0', port=60000)