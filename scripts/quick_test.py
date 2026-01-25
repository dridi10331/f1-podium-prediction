#!/usr/bin/env python3
"""
Quick test of the F1 Production System
Tests model loading and basic prediction functionality
"""

import json
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_model_loading():
    """Test that the production model loads correctly"""
    print("🔄 Testing model loading...")
    
    try:
        from production_app import f1_api
        
        # Check model components
        assert f1_api.model is not None, "Model not loaded"
        assert f1_api.scaler is not None, "Scaler not loaded"
        assert f1_api.circuit_encoder is not None, "Circuit encoder not loaded"
        assert len(f1_api.feature_names) > 0, "Feature names not loaded"
        
        print("✅ Model loading successful")
        print(f"   Features: {len(f1_api.feature_names)}")
        print(f"   Model type: {type(f1_api.model).__name__}")
        return True
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

def test_prediction():
    """Test basic prediction functionality"""
    print("\n🔄 Testing prediction functionality...")
    
    try:
        from production_app import f1_api
        
        # Test data for a strong podium candidate
        test_data = {
            'grid': 1,  # Pole position
            'quali_position': 1,
            'year': 2024,
            'round': 10,
            'circuit_id': 1,
            'driver_recent_podium_rate': 0.4,  # Good recent form
            'constructor_recent_podium_rate': 0.35,
            'driver_circuit_podium_rate': 0.3,
            'constructor_circuit_podium_rate': 0.25,
            'races_since_last_podium': 2
        }
        
        result, status = f1_api.predict(test_data)
        
        assert status == 200, f"Prediction failed with status {status}"
        assert 'prediction' in result, "Missing prediction field"
        assert 'probability_podium' in result, "Missing probability field"
        assert 'confidence_score' in result, "Missing confidence field"
        
        print("✅ Prediction successful")
        print(f"   Prediction: {result['prediction']}")
        print(f"   Podium probability: {result['probability_podium']}%")
        print(f"   Confidence: {result['confidence_score']}")
        print(f"   Risk level: {result['risk_level']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return False

def test_validation():
    """Test input validation"""
    print("\n🔄 Testing input validation...")
    
    try:
        from production_app import f1_api
        
        # Test with invalid data
        invalid_data = {
            'grid': 25,  # Invalid grid position
            'quali_position': 1,
            'year': 2024,
            'round': 10,
            'circuit_id': 1,
            'driver_recent_podium_rate': 1.5,  # Invalid rate
            'constructor_recent_podium_rate': 0.25
        }
        
        result, status = f1_api.predict(invalid_data)
        
        assert status == 400, "Should have failed validation"
        assert 'error' in result, "Should have error message"
        
        print("✅ Validation working correctly")
        print(f"   Correctly rejected invalid input")
        
        return True
        
    except Exception as e:
        print(f"❌ Validation test failed: {e}")
        return False

def test_api_endpoints():
    """Test API endpoints"""
    print("\n🔄 Testing API endpoints...")
    
    try:
        from production_app import app
        
        with app.test_client() as client:
            # Test health endpoint
            response = client.get('/health')
            assert response.status_code == 200, "Health check failed"
            
            health_data = json.loads(response.data)
            assert health_data['status'] == 'healthy', "System not healthy"
            
            # Test API info endpoint
            response = client.get('/api/info')
            assert response.status_code == 200, "API info failed"
            
            info_data = json.loads(response.data)
            assert 'name' in info_data, "Missing API name"
            assert 'features' in info_data, "Missing features info"
            
            print("✅ API endpoints working")
            print(f"   Health status: {health_data['status']}")
            print(f"   API version: {info_data.get('version', 'unknown')}")
            
            return True
            
    except Exception as e:
        print(f"❌ API endpoint test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🏁 F1 Production System - Quick Test Suite")
    print("=" * 50)
    
    tests = [
        ("Model Loading", test_model_loading),
        ("Prediction Functionality", test_prediction),
        ("Input Validation", test_validation),
        ("API Endpoints", test_api_endpoints)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"❌ {test_name} crashed: {e}")
    
    print("\n" + "=" * 50)
    print(f"🎯 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED - System is ready for production!")
        print("\nNext steps:")
        print("1. Start the server: python production_app.py")
        print("2. Open browser: http://localhost:5000")
        print("3. Deploy with Docker: docker-compose up -d")
        return True
    else:
        print("❌ Some tests failed - check the errors above")
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)