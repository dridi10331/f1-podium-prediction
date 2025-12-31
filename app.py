from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

script_dir = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, 
            template_folder=os.path.join(script_dir, 'templates'),
            static_folder=os.path.join(script_dir, 'static'))

# Load model and scaler
model = joblib.load(os.path.join(script_dir, 'model.pkl'))
scaler = joblib.load(os.path.join(script_dir, 'scaler.pkl'))

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/api', methods=['GET'])
def api_info():
    return jsonify({
        "message": "F1 Podium Prediction API",
        "endpoints": {
            "/": "Web interface",
            "/predict": "POST - Predict podium"
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    
    required = ['grid', 'quali_position', 'driver_podium_rate', 'constructor_podium_rate', 'year']
    
    for feat in required:
        if feat not in data:
            return jsonify({"error": f"Missing feature: {feat}"}), 400
    
    features = np.array([[
        data['grid'],
        data['quali_position'],
        data['driver_podium_rate'],
        data['constructor_podium_rate'],
        data['year']
    ]])
    
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]
    
    return jsonify({
        "prediction": "PODIUM" if prediction == 1 else "NO PODIUM",
        "probability_podium": round(float(probability[1]) * 100, 2),
        "probability_no_podium": round(float(probability[0]) * 100, 2)
    })

if __name__ == '__main__':
    app.run(debug=True)
