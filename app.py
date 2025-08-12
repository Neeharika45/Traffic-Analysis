from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
import warnings
import os
import matplotlib
matplotlib.use('Agg')  # for headless environments
import matplotlib.pyplot as plt
from io import BytesIO
import base64

warnings.filterwarnings('ignore')

app = Flask(__name__, static_url_path='')

# Global variables
regr = None
x_scaler = None
y_scaler = None
data = None


def generate_hourly_traffic(total_volume):
    """Generate synthetic hourly distribution based on typical pattern."""
    typical_weights = np.array([
        0.01, 0.01, 0.01, 0.01, 0.02, 0.05, 0.08, 0.10,
        0.12, 0.08, 0.06, 0.05, 0.04, 0.04, 0.04, 0.06,
        0.08, 0.10, 0.08, 0.06, 0.03, 0.02, 0.01, 0.01
    ])
    typical_weights /= typical_weights.sum()
    hourly_volumes = total_volume * typical_weights
    noise = np.random.uniform(0.9, 1.1, size=24)
    hourly_volumes = np.maximum(np.round(hourly_volumes * noise), 0)
    return hourly_volumes


def load_and_train_model():
    """Load dataset, preprocess, and train model."""
    global regr, x_scaler, y_scaler, data

    print("Loading data...")
    data = pd.read_csv("traffic_volume_data.csv")

    # Parse date_time into datetime
    data['date'] = pd.to_datetime(data['date_time'], errors='coerce')

    # Convert Kelvin to Celsius for temperature
    data['temperature_c'] = data['temperature'] - 273.15

    # Extract 'day' from parsed datetime
    data['day'] = data['date'].dt.day

    # Features and target
    numeric_columns = ['is_holiday', 'temperature_c', 'weekday', 'hour', 'day', 'year', 'month']
    features = numeric_columns
    target = ['traffic_volume']

    # Sample limited rows for faster training
    sample_size = min(10000, len(data))
    data_sample = data.sample(sample_size).reset_index(drop=True)

    # Scaling
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    X_scaled = x_scaler.fit_transform(data_sample[features])
    y_scaled = y_scaler.fit_transform(data_sample[target]).flatten()

    print("Training model...")
    regr = MLPRegressor(random_state=1, max_iter=500)
    regr.fit(X_scaled, y_scaled)

    print("Model ready.")
    return regr, x_scaler, y_scaler, data


# Train at startup
if os.path.exists("traffic_volume_data.csv"):
    regr, x_scaler, y_scaler, data = load_and_train_model()
else:
    print("⚠ Dataset not found! Please place traffic_volume_data.csv in the same folder.")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Parse form data
        date_str = request.form['date']  # yyyy-mm-dd
        is_holiday = 1 if request.form['isholiday'] == 'yes' else 0
        temperature_c = float(request.form['temperature'])  # Celsius
        weekday = int(request.form['day'])
        hour = int(request.form['time'][:2])
        day = int(date_str[8:])
        year = int(date_str[:4])
        month = int(date_str[5:7])

        # Features for prediction
        features = [is_holiday, temperature_c, weekday, hour, day, year, month]

        # Predict
        features_scaled = x_scaler.transform([features])
        pred_scaled = regr.predict(features_scaled).reshape(-1, 1)
        actual_traffic = y_scaler.inverse_transform(pred_scaled)[0][0]
        
        # Debug: Print prediction details
        print(f"Input features: {features}")
        print(f"Predicted traffic volume: {actual_traffic:.2f}")

        # ---- Traffic condition ----
        if actual_traffic <= 1800:
            traffic_condition, traffic_color = "Very Light Traffic", "green"
        elif actual_traffic <= 2000:
            traffic_condition, traffic_color = "Light Traffic", "lightgreen"
        elif actual_traffic <= 2200:
            traffic_condition, traffic_color = "Normal Traffic", "darkyellow"
        elif actual_traffic <= 2400:
            traffic_condition, traffic_color = "Moderate Traffic", "orange"
        elif actual_traffic <= 2600:
            traffic_condition, traffic_color = "Heavy Traffic", "red"
        else:
            traffic_condition, traffic_color = "Severe Traffic", "darkred"

        # ---- Temperature histogram ----
        img_hist = BytesIO()
        filter_date = pd.to_datetime(date_str).date()
        day_temps = data[data['date'].dt.date == filter_date]['temperature_c']
        if day_temps.empty:
            day_temps = data['temperature_c']
        plt.hist(day_temps, bins=10, color='blue', edgecolor='black')
        plt.title(f"Temperature Distribution on {date_str}")
        plt.xlabel("Temperature (°C)")
        plt.ylabel("Frequency")
        plt.savefig(img_hist, format='png')
        plt.close()
        hist_url = base64.b64encode(img_hist.getvalue()).decode('utf8')

        # ---- Simple traffic trend ----
        img_graph = BytesIO()
        plt.plot([0, 1], [0, actual_traffic], marker='o', color='red')
        plt.title("Traffic Volume Trend")
        plt.xlabel("Time Step")
        plt.ylabel("Traffic Volume")
        plt.savefig(img_graph, format='png')
        plt.close()
        graph_url = base64.b64encode(img_graph.getvalue()).decode('utf8')

        # ---- Hourly average (real or synthetic) ----
        avg_url = None
        daily_data = data[data['date'].dt.date == filter_date]
        if not daily_data.empty and 'hour' in daily_data.columns:
            hourly_avg = daily_data.groupby('hour')['traffic_volume'].mean()
            hourly_avg = hourly_avg.reindex(range(24), fill_value=0)
        else:
            hourly_avg = pd.Series(generate_hourly_traffic(actual_traffic), index=range(24))

        img_avg = BytesIO()
        plt.figure(figsize=(8, 4))
        plt.plot(hourly_avg.index, hourly_avg.values, marker='o', color='blue')
        plt.title(f"Average Traffic Volume for {date_str}")
        plt.xlabel("Hour of Day")
        plt.ylabel("Average Traffic Volume")
        plt.xticks(range(0, 24))
        plt.grid(True)
        plt.savefig(img_avg, format='png')
        plt.close()
        avg_url = base64.b64encode(img_avg.getvalue()).decode('utf8')

        return render_template(
            'output.html',
            statement=f"Predicted Traffic Volume: {actual_traffic:.2f} ({traffic_condition})",
            traffic_color=traffic_color,
            hist_url=hist_url,
            graph_url=graph_url,
            avg_url=avg_url
        )

    except Exception as e:
        return render_template('output.html', statement=f"Error: {str(e)}")


if __name__ == '__main__':
    print("Starting Flask app...")
    app.run(debug=True, host='127.0.0.1', port=5000)
