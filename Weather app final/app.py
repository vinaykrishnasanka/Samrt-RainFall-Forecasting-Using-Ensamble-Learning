from flask import Flask, render_template, request, jsonify
import pandas as pd
import plotly.express as px
import plotly.io as pio
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("district_wise_rainfall.csv")

# Sort states alphabetically
df['STATE_UT_NAME'] = df['STATE_UT_NAME'].astype(str)  # Ensure consistent type
states_sorted = sorted(df['STATE_UT_NAME'].unique())  # Alphabetical sorting

# Train model
def prepare_data():
    features = df[['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']]
    target = df['ANNUAL']
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = r2_score(y_test, y_pred) * 100
    return model, accuracy

model, accuracy = prepare_data()

# Print model accuracy in terminal
print(f"🌟 Model Trained Successfully! Accuracy: {accuracy:.2f}%")

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html', states=states_sorted, accuracy=round(accuracy, 2))

@app.route('/districts', methods=['POST'])
def get_districts():
    data = request.get_json()
    state = data.get('state')
    if not state:
        return jsonify({'error': 'State parameter is missing'}), 400

    districts = sorted(df[df['STATE_UT_NAME'] == state]['DISTRICT'].unique().tolist())  # Alphabetical sorting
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

if __name__ == '__main__':
    app.run(debug=True)
