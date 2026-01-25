#!/usr/bin/env python3
"""
F1 Podium Prediction System
Production-grade machine learning system for predicting Formula 1 podium finishes
"""

from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load production model
print("Loading production model...")
try:
    model = joblib.load('models/production_model.pkl')
    scaler = joblib.load('models/production_scaler.pkl')
    circuit_encoder = joblib.load('models/circuit_encoder.pkl')
    
    # Load feature names
    with open('models/feature_names.txt', 'r') as f:
        feature_names = [line.strip() for line in f.readlines()]
    
    print("✅ Production model loaded successfully!")
    print(f"Features: {len(feature_names)}")
    use_production_model = True
except Exception as e:
    print(f"❌ Error loading production model: {e}")
    model = None
    use_production_model = False

@app.route('/')
def home():
    return '''
    <html>
    <head>
        <title>F1 Podium Prediction</title>
        <style>
            body { font-family: Arial; margin: 40px; background: #1a1a2e; color: white; }
            h1 { color: #e10600; text-align: center; }
            .container { max-width: 500px; margin: 0 auto; }
            input { width: 100%; padding: 10px; margin: 5px 0; }
            button { background: #e10600; color: white; padding: 15px; width: 100%; border: none; cursor: pointer; }
            .result { margin-top: 20px; padding: 20px; background: rgba(255,255,255,0.1); display: none; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🏎️ F1 Podium Prediction</h1>
            <div>
                <label>Grid Position:</label>
                <input type="number" id="grid" value="1" min="1" max="20">
                
                <label>Qualifying Position:</label>
                <input type="number" id="quali" value="1" min="1" max="20">
                
                <label>Driver Podium Rate (0-1):</label>
                <input type="number" id="driver_rate" value="0.30" step="0.01" min="0" max="1">
                
                <label>Constructor Podium Rate (0-1):</label>
                <input type="number" id="constructor_rate" value="0.25" step="0.01" min="0" max="1">
                
                <label>Year:</label>
                <input type="number" id="year" value="2024" min="1950" max="2025">
                
                <button onclick="predict()">🏁 Predict Podium</button>
            </div>
            
            <div class="result" id="result">
                <h2>Result:</h2>
                <div id="prediction"></div>
            </div>
        </div>
        
        <script>
        async function predict() {
            const data = {
                grid: parseInt(document.getElementById('grid').value),
                quali_position: parseInt(document.getElementById('quali').value),
                driver_podium_rate: parseFloat(document.getElementById('driver_rate').value),
                constructor_podium_rate: parseFloat(document.getElementById('constructor_rate').value),
                year: parseInt(document.getElementById('year').value)
            };
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                document.getElementById('result').style.display = 'block';
                document.getElementById('prediction').innerHTML = 
                    '<h3 style="color: ' + (result.prediction === 'PODIUM' ? '#00ff88' : '#ff4444') + '">' + result.prediction + '</h3>' +
                    '<p>Podium: ' + result.probability_podium + '%</p>' +
                    '<p>No Podium: ' + result.probability_no_podium + '%</p>' +
                    '<p><small>Model: ' + (result.model_type || 'production') + '</small></p>';
                    
            } catch (error) {
                alert('Error: ' + error.message);
            }
        }
        </script>
    </body>
    </html>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded"}), 500
    
    data = request.get_json()
    
    if use_production_model:
        # Production model with advanced features
        circuit_id = data.get('circuit_id', 1)
        circuit_encoded = circuit_encoder.transform([circuit_id])[0]
        
        features = np.array([[
            float(data['grid']),
            float(data['quali_position']),
            int(data['year']),
            int(data.get('round', 10)),
            circuit_encoded,
            float(data['driver_podium_rate']),
            float(data['constructor_podium_rate']),
            float(data.get('driver_circuit_podium_rate', 0.1)),
            float(data.get('constructor_circuit_podium_rate', 0.1)),
            float(data.get('driver_recent_avg_position', 10.0)),
            float(data.get('constructor_recent_avg_position', 8.0)),
            int(data.get('races_since_last_podium', 5))
        ]])
    else:
        # Basic model fallback
        features = np.array([[
            float(data['grid']),
            float(data['quali_position']),
            float(data['driver_podium_rate']),
            float(data['constructor_podium_rate']),
            int(data['year'])
        ]])
    
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    return jsonify({
        "prediction": "PODIUM" if prediction == 1 else "NO PODIUM",
        "probability_podium": round(float(probabilities[1]) * 100, 2),
        "probability_no_podium": round(float(probabilities[0]) * 100, 2),
        "model_type": "production" if use_production_model else "basic"
    })

if __name__ == '__main__':
    print("🚀 Starting F1 Prediction System on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)