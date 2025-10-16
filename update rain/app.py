from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load the model and scaler
with open("rain_prediction_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", prediction=None, bg_image="static/clear.png")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form
        # Parse inputs from form
        temp = float(data["temperature"])
        humidity = float(data["humidity"])
        wind_speed = float(data["wind_speed"])
        wind_direction = float(data["wind_direction"])
        pressure = float(data["pressure"])
        cloud_cover = float(data["cloud_cover"])

        # Create input array and scale it
        input_data = np.array([[temp, humidity, wind_speed, wind_direction, pressure, cloud_cover]])
        input_scaled = scaler.transform(input_data)

        # Predict using scikit-learn stacking model
        prediction = model.predict(input_scaled)[0]

        # Set result and background image
        if prediction == 1:
            bg_image = "static/rain.png"
            message = "🌧️ Rain is Expected!"
        else:
            bg_image = "static/clear.png"
            message = "☀️ No Rain Expected."

        return render_template("index.html", prediction=message, bg_image=bg_image)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)
