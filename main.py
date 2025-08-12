import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
import os

# Suppress warnings
warnings.filterwarnings('ignore')

def process_data():
    """Process the raw data and create features"""
    print("Loading data...")
    data = pd.read_csv('traffic_volume_data.csv')
    
    # Sort by date_time
    data = data.sort_values(by=['date_time'], ascending=True).reset_index(drop=True)
    
    # Create lag features for traffic volume
    last_n_hours = [1, 2, 3, 4, 5, 6]
    for n in last_n_hours:
        data[f'last_{n}_hour_traffic'] = data['traffic_volume'].shift(n)
    
    # Remove rows with NaN values
    data = data.dropna().reset_index(drop=True)
    
    # Convert holiday to numeric
    data.loc[data['is_holiday'] != 'None', 'is_holiday'] = 1
    data.loc[data['is_holiday'] == 'None', 'is_holiday'] = 0
    data['is_holiday'] = data['is_holiday'].astype(int)
    
    # Extract datetime features
    data['date_time'] = pd.to_datetime(data['date_time'])
    data['hour'] = data['date_time'].map(lambda x: int(x.strftime("%H")))
    data['month_day'] = data['date_time'].map(lambda x: int(x.strftime("%d")))
    data['weekday'] = data['date_time'].map(lambda x: x.weekday()+1)
    data['month'] = data['date_time'].map(lambda x: int(x.strftime("%m")))
    data['year'] = data['date_time'].map(lambda x: int(x.strftime("%Y")))
    
    # Save processed data
    data.to_csv("traffic_volume_data.csv", index=None)
    print("Data columns:", data.columns.tolist())
    print("Processed data saved to traffic_volume_data.csv")
    
    return data

def create_visualizations(data):
    """Create and save visualizations"""
    print("Creating visualizations...")
    
    # Set up plotting
    sns.set()
    plt.rcParams['font.sans-serif'] = ['Arial']  # Use Arial instead of SimHei
    plt.rcParams['axes.unicode_minus'] = False
    
    # Sample data for visualization
    sample_size = min(10000, len(data))
    data_sample = data.sample(sample_size).reset_index(drop=True)
    
    # Create histogram
    plt.figure(figsize=(10, 6))
    data_sample['traffic_volume'].hist(bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    plt.title('Traffic Volume Distribution', fontsize=16)
    plt.xlabel('Traffic Volume', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('static/histo.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create trend plots
    metrics = ['month', 'month_day', 'weekday', 'hour']
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.ravel()
    
    for i, metric in enumerate(metrics):
        if i < len(axes):
            mean_traffic = data_sample.groupby(metric)['traffic_volume'].mean()
            axes[i].plot(mean_traffic.index, mean_traffic.values, '-o', markersize=4)
            axes[i].set_xlabel(metric.title(), fontsize=10)
            axes[i].set_ylabel("Mean Traffic Volume", fontsize=10)
            axes[i].set_title(f"Traffic Trend by {metric.title()}", fontsize=12)
            axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('static/graphs.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Visualizations saved to static/histo.png and static/graphs.png")

def train_model(data):
    """Train the machine learning model"""
    print("Training model...")
    
    # Sample data for training
    sample_size = min(10000, len(data))
    data_sample = data.sample(sample_size).reset_index(drop=True)
    
    # Define features
    numeric_columns = ['is_holiday', 'temperature', 'weekday', 'hour', 'month_day', 'year', 'month']
    features = numeric_columns
    target = ['traffic_volume']
    
    # Prepare features and target
    X = data_sample[features]
    y = data_sample[target]
    
    # Scale the data
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    
    X_scaled = x_scaler.fit_transform(X)
    y_scaled = y_scaler.fit_transform(y).flatten()
    
    # Train the model
    regr = MLPRegressor(random_state=1, max_iter=500)
    regr.fit(X_scaled, y_scaled)
    
    # Test predictions
    test_predictions = regr.predict(X_scaled[:10])
    actual_values = y_scaled[:10]
    
    print("Model training completed!")
    print("Sample predictions:", test_predictions)
    print("Actual values:", actual_values)
    
    return regr, x_scaler, y_scaler

if __name__ == "__main__":
    print("Starting data processing and model training...")
    
    # Process data
    data = process_data()
    
    # Create visualizations
    create_visualizations(data)
    
    # Train model
    model, x_scaler, y_scaler = train_model(data)
    
    print("\n" + "="*50)
    print("SUCCESS! All processing completed.")
    print("Files created:")
    print("- traffic_volume_data.csv (processed data)")
    print("- static/histo.png (traffic volume histogram)")
    print("- static/graphs.png (traffic trend plots)")
    print("\nYou can now run 'python app.py' to start the Flask web application.")
    print("="*50)

