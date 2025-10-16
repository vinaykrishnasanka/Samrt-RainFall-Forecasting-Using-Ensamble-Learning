from flask import Flask, render_template, request, jsonify
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

# Load dataset
df = pd.read_csv("district_wise_rainfall.csv")

# Sort states alphabetically
df['STATE_UT_NAME'] = df['STATE_UT_NAME'].astype(str)
states_sorted = sorted(df['STATE_UT_NAME'].unique())

# Train model
def prepare_data():
    features = df[['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']]
    target = df['ANNUAL']
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred) * 100
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return model, r2, mae, rmse

model, r2, mae, rmse = prepare_data()

# Print model metrics in terminal
print(f"🌟 Model Trained Successfully!")
print(f"R² Score: {r2:.2f}%")
print(f"MAE: {mae:.2f} mm")
print(f"RMSE: {rmse:.2f} mm")

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', states=states_sorted,
                           accuracy=round(r2, 2),
                           mae=round(mae, 2),
                           rmse=round(rmse, 2))

@app.route('/districts', methods=['POST'])
def get_districts():
    data = request.get_json()
    state = data.get('state')
    if not state:
        return jsonify({'error': 'State parameter is missing'}), 400

    districts = sorted(df[df['STATE_UT_NAME'] == state]['DISTRICT'].unique().tolist())
    return jsonify(districts)

@app.route('/visualize', methods=['POST'])
def visualize():
    data = request.get_json()
    district = data.get('district')

    if not district:
        return jsonify({'error': 'District is missing'}), 400

    district_data = df[df['DISTRICT'] == district]
    
    fig = px.line(
        x=['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC'],
        y=district_data.iloc[0, 2:14].values,
        title=f'Rainfall Trend for {district}',
        labels={'x': 'Month', 'y': 'Rainfall (mm)'}
    )
    graph_html = pio.to_html(fig, full_html=False)
    return jsonify({'graph': graph_html})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    district = data.get('district')

    if not district:
        return jsonify({'error': 'District is missing'}), 400

    district_data = df[df['DISTRICT'] == district]
    features = district_data[['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']]
    prediction = model.predict(features)[0]
    return jsonify({'prediction': round(prediction, 2)})

@app.route('/metrics')
def metrics_chart():
    fig = go.Figure(data=[
        go.Bar(name='MAE', x=['MAE'], y=[mae], marker_color='indianred'),
        go.Bar(name='RMSE', x=['RMSE'], y=[rmse], marker_color='orange'),
        go.Bar(name='R² (%)', x=['R²'], y=[r2], marker_color='seagreen')
    ])
    fig.update_layout(title='Model Performance Metrics', barmode='group')
    chart_html = pio.to_html(fig, full_html=False)
    return jsonify({'graph': chart_html})

if __name__ == '__main__':
    app.run(debug=True)
