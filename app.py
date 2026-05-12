import numpy as np
from flask import Flask, request, render_template
import pickle

# Create Flask app
app = Flask(__name__)
# Load the trained model
model = pickle.load(open("model.pkl", "rb"))

# Home route
@app.route("/")
def home():
    return render_template("index.html")

# Predict route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        float_features = [float(x) for x in request.form.values()]
        features = [np.array(float_features)]
        prediction = model.predict(features)
        return render_template("index.html", prediction_text=f"The Predicted Crop is: {prediction[0]}")
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")
# Run the app
if __name__ == "__main__":
    app.run(debug=True)
