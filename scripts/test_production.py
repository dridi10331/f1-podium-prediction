"""
Comprehensive test suite for F1 Production System
Tests model accuracy, API endpoints, and system reliability
"""

import pytest
import json
import numpy as np
import pandas as pd
from production_app import app, f1_api
import tempfile
import os

@pytest.fixture
def client():
    """Test client fixture"""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

@pytest.fixture
def sample_prediction_data():
    """Sample valid prediction data"""
    return {
        'grid': 1,
        'quali_position': 1,
        'year': 2024,
        'round': 10,
        'circuit_id': 1,
        'driver_recent_podium_rate': 0.3,
        'constructor_recent_podium_rate': 0.25,
        'driver_circuit_podium_rate': 0.2,
        'constructor_circuit_podium_rate': 0.15,
        'races_since_last_podium': 5
    }

class TestAPI:
    """Test API endpoints"""
    
    def test_health_check(self, client):
        """Test health check endpoint"""
        response = client.get('/health')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['status'] == 'healthy'
        assert 'model_loaded' in data
        assert 'timestamp' in data
    
    def test_api_info(self, client):
        """Test API info endpoint"""
        response = client.get('/api/info')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert 'name' in data
        assert 'version' in data
        assert 'features' in data
        assert 'endpoints' in data
    
    def test_home_page(self, client):
        """Test home page loads"""
        response = client.get('/')
        assert response.status_code == 200
        assert b'F1 Podium Prediction' in response.data
    
    def test_valid_prediction(self, client, sample_prediction_data):
        """Test valid prediction request"""
        response = client.post('/api/predict',
                             data=json.dumps(sample_prediction_data),
                             content_type='application/json')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        
        # Check required fields
        assert 'prediction' in data
        assert data['prediction'] in ['PODIUM', 'NO_PODIUM']
        assert 'probability_podium' in data
        assert 'probability_no_podium' in data
        assert 'confidence_score' in data
        assert 'risk_level' in data
        assert 'timestamp' in data
        
        # Check probability bounds
        assert 0 <= data['probability_podium'] <= 100
        assert 0 <= data['probability_no_podium'] <= 100
        assert abs(data['probability_podium'] + data['probability_no_podium'] - 100) < 0.1
        
        # Check confidence score
        assert 0 <= data['confidence_score'] <= 1
    
    def test_missing_fields(self, client):
        """Test prediction with missing fields"""
        incomplete_data = {'grid': 1, 'quali_position': 1}
        
        response = client.post('/api/predict',
                             data=json.dumps(incomplete_data),
                             content_type='application/json')
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
        assert 'Validation failed' in data['error']
    
    def test_invalid_ranges(self, client, sample_prediction_data):
        """Test prediction with invalid value ranges"""
        invalid_data = sample_prediction_data.copy()
        invalid_data['grid'] = 25  # Invalid grid position
        
        response = client.post('/api/predict',
                             data=json.dumps(invalid_data),
                             content_type='application/json')
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
    
    def test_batch_prediction(self, client, sample_prediction_data):
        """Test batch prediction endpoint"""
        batch_data = {
            'predictions': [
                sample_prediction_data,
                {**sample_prediction_data, 'grid': 5, 'quali_position': 5}
            ]
        }
        
        response = client.post('/api/batch_predict',
                             data=json.dumps(batch_data),
                             content_type='application/json')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        
        assert 'batch_results' in data
        assert len(data['batch_results']) == 2
        assert 'total_predictions' in data
        assert data['total_predictions'] == 2
    
    def test_batch_size_limit(self, client, sample_prediction_data):
        """Test batch prediction size limit"""
        large_batch = {
            'predictions': [sample_prediction_data] * 101  # Exceeds limit
        }
        
        response = client.post('/api/batch_predict',
                             data=json.dumps(large_batch),
                             content_type='application/json')
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'Maximum 100 predictions' in data['error']
    
    def test_invalid_content_type(self, client):
        """Test invalid content type"""
        response = client.post('/api/predict',
                             data='invalid data',
                             content_type='text/plain')
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'Content-Type must be application/json' in data['error']
    
    def test_404_endpoint(self, client):
        """Test 404 handling"""
        response = client.get('/nonexistent')
        assert response.status_code == 404
        data = json.loads(response.data)
        assert 'Endpoint not found' in data['error']

class TestModel:
    """Test model functionality"""
    
    def test_model_loaded(self):
        """Test that model is properly loaded"""
        assert f1_api.model is not None
        assert f1_api.scaler is not None
        assert f1_api.circuit_encoder is not None
        assert len(f1_api.feature_names) > 0
    
    def test_feature_preparation(self, sample_prediction_data):
        """Test feature preparation"""
        features = f1_api.prepare_features(sample_prediction_data)
        
        assert features.shape[0] == 1  # Single prediction
        assert features.shape[1] == len(f1_api.feature_names)
        assert not np.isnan(features).any()
    
    def test_prediction_consistency(self, sample_prediction_data):
        """Test prediction consistency"""
        # Make same prediction multiple times
        results = []
        for _ in range(5):
            result, status = f1_api.predict(sample_prediction_data)
            assert status == 200
            results.append(result)
        
        # All predictions should be identical
        first_prediction = results[0]['prediction']
        first_probability = results[0]['probability_podium']
        
        for result in results[1:]:
            assert result['prediction'] == first_prediction
            assert abs(result['probability_podium'] - first_probability) < 0.001
    
    def test_extreme_values(self):
        """Test model with extreme but valid values"""
        extreme_data = {
            'grid': 20,  # Last position
            'quali_position': 20,
            'year': 2024,
            'round': 1,
            'circuit_id': 1,
            'driver_recent_podium_rate': 0.0,  # No recent podiums
            'constructor_recent_podium_rate': 0.0,
            'driver_circuit_podium_rate': 0.0,
            'constructor_circuit_podium_rate': 0.0,
            'races_since_last_podium': 50
        }
        
        result, status = f1_api.predict(extreme_data)
        assert status == 200
        assert result['prediction'] == 'NO_PODIUM'  # Should predict no podium
        assert result['probability_podium'] < 20  # Low probability
    
    def test_champion_scenario(self):
        """Test model with championship-winning scenario"""
        champion_data = {
            'grid': 1,  # Pole position
            'quali_position': 1,
            'year': 2024,
            'round': 10,
            'circuit_id': 1,
            'driver_recent_podium_rate': 0.8,  # High recent performance
            'constructor_recent_podium_rate': 0.7,
            'driver_circuit_podium_rate': 0.6,
            'constructor_circuit_podium_rate': 0.5,
            'races_since_last_podium': 0
        }
        
        result, status = f1_api.predict(champion_data)
        assert status == 200
        assert result['probability_podium'] > 50  # Should have high probability

class TestValidation:
    """Test input validation"""
    
    def test_input_validation_success(self):
        """Test successful validation"""
        valid_data = {
            'grid': 1,
            'quali_position': 1,
            'year': 2024,
            'round': 10,
            'circuit_id': 1,
            'driver_recent_podium_rate': 0.3,
            'constructor_recent_podium_rate': 0.25
        }
        
        is_valid, errors = f1_api.validate_input(valid_data)
        assert is_valid
        assert len(errors) == 0
    
    def test_missing_required_fields(self):
        """Test validation with missing fields"""
        incomplete_data = {'grid': 1}
        
        is_valid, errors = f1_api.validate_input(incomplete_data)
        assert not is_valid
        assert len(errors) > 0
        assert any('Missing required field' in error for error in errors)
    
    def test_invalid_ranges(self):
        """Test validation with invalid ranges"""
        invalid_data = {
            'grid': 25,  # Invalid
            'quali_position': 1,
            'year': 2024,
            'round': 10,
            'circuit_id': 1,
            'driver_recent_podium_rate': 1.5,  # Invalid
            'constructor_recent_podium_rate': 0.25
        }
        
        is_valid, errors = f1_api.validate_input(invalid_data)
        assert not is_valid
        assert len(errors) >= 2  # At least 2 validation errors

class TestPerformance:
    """Test system performance"""
    
    def test_prediction_speed(self, sample_prediction_data):
        """Test prediction response time"""
        import time
        
        start_time = time.time()
        result, status = f1_api.predict(sample_prediction_data)
        end_time = time.time()
        
        assert status == 200
        assert (end_time - start_time) < 1.0  # Should complete in under 1 second
    
    def test_concurrent_predictions(self, sample_prediction_data):
        """Test handling multiple concurrent predictions"""
        import threading
        import time
        
        results = []
        errors = []
        
        def make_prediction():
            try:
                result, status = f1_api.predict(sample_prediction_data)
                results.append((result, status))
            except Exception as e:
                errors.append(e)
        
        # Create 10 concurrent threads
        threads = []
        for _ in range(10):
            thread = threading.Thread(target=make_prediction)
            threads.append(thread)
        
        # Start all threads
        start_time = time.time()
        for thread in threads:
            thread.start()
        
        # Wait for completion
        for thread in threads:
            thread.join()
        
        end_time = time.time()
        
        # Check results
        assert len(errors) == 0, f"Errors occurred: {errors}"
        assert len(results) == 10
        assert all(status == 200 for _, status in results)
        assert (end_time - start_time) < 5.0  # Should complete in under 5 seconds

if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v', '--tb=short'])