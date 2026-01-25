"""
Production F1 Prediction API
- Proper error handling and validation
- Request logging and monitoring
- Model versioning and health checks
- Real-time prediction capabilities
- Production-ready deployment
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os
import logging
import json
from datetime import datetime
import traceback
from functools import wraps
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('f1_api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class F1ProductionAPI:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.circuit_encoder = None
        self.feature_names = []
        self.model_metadata = {}
        self.load_model()
        
    def load_model(self):
        """Load production model and artifacts"""
        try:
            # Load model artifacts
            self.model = joblib.load('production_model.pkl')
            self.scaler = joblib.load('production_scaler.pkl')
            self.circuit_encoder = joblib.load('circuit_encoder.pkl')
            
            # Load feature names
            with open('feature_names.txt', 'r') as f:
                self.feature_names = [line.strip() for line in f.readlines()]
            
            # Load metadata
            with open('model_metadata.json', 'r') as f:
                self.model_metadata = json.load(f)
            
            logger.info("Production model loaded successfully")
            logger.info(f"Model trained on: {self.model_metadata.get('training_date', 'Unknown')}")
            logger.info(f"Features: {len(self.feature_names)}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    def validate_input(self, data):
        """Validate prediction input"""
        required_fields = [
            'grid', 'quali_position', 'year', 'round', 'circuit_id',
            'driver_recent_podium_rate', 'constructor_recent_podium_rate'
        ]
        
        errors = []
        
        # Check required fields
        for field in required_fields:
            if field not in data:
                errors.append(f"Missing required field: {field}")
        
        if errors:
            return False, errors
        
        # Validate ranges
        validations = [
            ('grid', 1, 20, "Grid position must be between 1-20"),
            ('quali_position', 1, 20, "Qualifying position must be between 1-20"),
            ('year', 1950, 2030, "Year must be between 1950-2030"),
            ('round', 1, 25, "Round must be between 1-25"),
            ('driver_recent_podium_rate', 0, 1, "Driver podium rate must be between 0-1"),
            ('constructor_recent_podium_rate', 0, 1, "Constructor podium rate must be between 0-1")
        ]
        
        for field, min_val, max_val, error_msg in validations:
            if field in data:
                try:
                    val = float(data[field])
                    if not (min_val <= val <= max_val):
                        errors.append(error_msg)
                except (ValueError, TypeError):
                    errors.append(f"{field} must be a valid number")
        
        return len(errors) == 0, errors
    
    def prepare_features(self, data):
        """Prepare features for prediction"""
        try:
            # Encode circuit
            circuit_encoded = self.circuit_encoder.transform([data.get('circuit_id', 1)])[0]
            
            # Create feature vector
            features = {
                'grid': float(data['grid']),
                'quali_position': float(data['quali_position']),
                'year': int(data['year']),
                'round': int(data['round']),
                'circuit_encoded': circuit_encoded,
                'driver_recent_podium_rate': float(data.get('driver_recent_podium_rate', 0.2)),
                'constructor_recent_podium_rate': float(data.get('constructor_recent_podium_rate', 0.15)),
                'driver_circuit_podium_rate': float(data.get('driver_circuit_podium_rate', 0.1)),
                'constructor_circuit_podium_rate': float(data.get('constructor_circuit_podium_rate', 0.1)),
                'driver_recent_avg_position': float(data.get('driver_recent_avg_position', 10.0)),
                'constructor_recent_avg_position': float(data.get('constructor_recent_avg_position', 8.0)),
                'races_since_last_podium': int(data.get('races_since_last_podium', 5))
            }
            
            # Create feature array in correct order
            feature_array = np.array([[features[name] for name in self.feature_names]])
            
            return feature_array
            
        except Exception as e:
            logger.error(f"Feature preparation failed: {str(e)}")
            raise
    
    def predict(self, data):
        """Make prediction with confidence scoring"""
        try:
            # Validate input
            is_valid, errors = self.validate_input(data)
            if not is_valid:
                return {'error': 'Validation failed', 'details': errors}, 400
            
            # Prepare features
            features = self.prepare_features(data)
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            # Make prediction
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            
            # Calculate confidence score
            confidence = max(probabilities)
            
            # Determine risk level
            if confidence >= 0.8:
                risk_level = "HIGH_CONFIDENCE"
            elif confidence >= 0.6:
                risk_level = "MEDIUM_CONFIDENCE"
            else:
                risk_level = "LOW_CONFIDENCE"
            
            result = {
                'prediction': 'PODIUM' if prediction == 1 else 'NO_PODIUM',
                'probability_podium': round(float(probabilities[1]) * 100, 2),
                'probability_no_podium': round(float(probabilities[0]) * 100, 2),
                'confidence_score': round(float(confidence), 3),
                'risk_level': risk_level,
                'model_version': self.model_metadata.get('training_date', 'unknown'),
                'timestamp': datetime.now().isoformat()
            }
            
            return result, 200
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            logger.error(traceback.format_exc())
            return {'error': 'Prediction failed', 'details': str(e)}, 500

# Initialize API
f1_api = F1ProductionAPI()
app = Flask(__name__, 
            template_folder='templates',
            static_folder='static')
CORS(app)

# Request logging decorator
def log_requests(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        start_time = time.time()
        
        # Log request
        logger.info(f"Request: {request.method} {request.path}")
        if request.is_json:
            logger.info(f"Request data: {request.get_json()}")
        
        # Execute request
        response = f(*args, **kwargs)
        
        # Log response time
        duration = time.time() - start_time
        logger.info(f"Response time: {duration:.3f}s")
        
        return response
    return decorated_function

@app.route('/', methods=['GET'])
def home():
    """Serve the main interface"""
    return render_template('production_index.html')

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        # Test model prediction with dummy data
        test_data = {
            'grid': 1,
            'quali_position': 1,
            'year': 2024,
            'round': 10,
            'circuit_id': 1,
            'driver_recent_podium_rate': 0.3,
            'constructor_recent_podium_rate': 0.25
        }
        
        result, status = f1_api.predict(test_data)
        
        if status == 200:
            return jsonify({
                'status': 'healthy',
                'model_loaded': True,
                'model_version': f1_api.model_metadata.get('training_date', 'unknown'),
                'features_count': len(f1_api.feature_names),
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({'status': 'unhealthy', 'error': result}), 500
            
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/info', methods=['GET'])
def api_info():
    """API information endpoint"""
    return jsonify({
        'name': 'F1 Podium Prediction API',
        'version': '2.0.0',
        'model_version': f1_api.model_metadata.get('training_date', 'unknown'),
        'features': f1_api.feature_names,
        'endpoints': {
            '/': 'Web interface',
            '/health': 'Health check',
            '/api/info': 'API information',
            '/api/predict': 'POST - Make prediction',
            '/api/batch_predict': 'POST - Batch predictions'
        },
        'data_range': f1_api.model_metadata.get('date_range', {}),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/predict', methods=['POST'])
@log_requests
def predict():
    """Single prediction endpoint"""
    try:
        if not request.is_json:
            return jsonify({'error': 'Content-Type must be application/json'}), 400
        
        data = request.get_json()
        result, status = f1_api.predict(data)
        
        return jsonify(result), status
        
    except Exception as e:
        logger.error(f"Prediction endpoint error: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/api/batch_predict', methods=['POST'])
@log_requests
def batch_predict():
    """Batch prediction endpoint"""
    try:
        if not request.is_json:
            return jsonify({'error': 'Content-Type must be application/json'}), 400
        
        data = request.get_json()
        
        if 'predictions' not in data or not isinstance(data['predictions'], list):
            return jsonify({'error': 'Request must contain "predictions" array'}), 400
        
        if len(data['predictions']) > 100:
            return jsonify({'error': 'Maximum 100 predictions per batch'}), 400
        
        results = []
        for i, prediction_data in enumerate(data['predictions']):
            result, status = f1_api.predict(prediction_data)
            results.append({
                'index': i,
                'result': result,
                'status': status
            })
        
        return jsonify({
            'batch_results': results,
            'total_predictions': len(results),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {str(error)}")
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    logger.info("Starting F1 Production API...")
    logger.info(f"Model version: {f1_api.model_metadata.get('training_date', 'unknown')}")
    logger.info(f"Features: {len(f1_api.feature_names)}")
    
    # Run in production mode
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,  # Never debug=True in production
        threaded=True
    )