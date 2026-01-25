#!/usr/bin/env python3
"""
F1 Prediction System - Deployment Verification
Quick verification that all components are working correctly
"""

import os
import sys
import joblib
import pandas as pd
import json

def verify_files():
    """Verify all required files exist"""
    print("🔍 Verifying file structure...")
    
    required_files = [
        'app.py',
        'production_app.py', 
        'production_config.py',
        'requirements.txt',
        'Dockerfile',
        'docker-compose.yml',
        'README.md',
        'LICENSE',
        '.gitignore'
    ]
    
    required_dirs = [
        'data',
        'models', 
        'scripts',
        'templates',
        'static'
    ]
    
    model_files = [
        'models/production_model.pkl',
        'models/production_scaler.pkl',
        'models/circuit_encoder.pkl',
        'models/feature_names.txt',
        'models/model_metadata.json'
    ]
    
    missing_files = []
    
    # Check files
    for file in required_files + model_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    # Check directories
    for dir in required_dirs:
        if not os.path.isdir(dir):
            missing_files.append(f"{dir}/")
    
    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    
    print("✅ All required files present")
    return True

def verify_models():
    """Verify models can be loaded"""
    print("🤖 Verifying model loading...")
    
    try:
        model = joblib.load('models/production_model.pkl')
        scaler = joblib.load('models/production_scaler.pkl')
        encoder = joblib.load('models/circuit_encoder.pkl')
        
        with open('models/feature_names.txt', 'r') as f:
            features = [line.strip() for line in f.readlines()]
        
        with open('models/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        print(f"✅ Model loaded: {metadata['model_type']}")
        print(f"✅ Features: {len(features)}")
        print(f"✅ Training date: {metadata['training_date'][:10]}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

def verify_data():
    """Verify data files exist and are readable"""
    print("📊 Verifying data files...")
    
    required_data = [
        'data/results.csv',
        'data/drivers.csv', 
        'data/constructors.csv',
        'data/races.csv',
        'data/qualifying.csv',
        'data/circuits.csv'
    ]
    
    for file in required_data:
        try:
            df = pd.read_csv(file)
            print(f"✅ {file}: {len(df)} records")
        except Exception as e:
            print(f"❌ {file}: {e}")
            return False
    
    return True

def verify_dependencies():
    """Verify Python dependencies"""
    print("📦 Verifying dependencies...")
    
    required_packages = [
        ('flask', 'flask'),
        ('scikit-learn', 'sklearn'),
        ('pandas', 'pandas'),
        ('numpy', 'numpy'),
        ('joblib', 'joblib')
    ]
    
    missing_packages = []
    
    for package_name, import_name in required_packages:
        try:
            __import__(import_name)
            print(f"✅ {package_name}")
        except ImportError:
            missing_packages.append(package_name)
            print(f"❌ {package_name}")
    
    if missing_packages:
        print(f"\n📥 Install missing packages:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    return True

def test_prediction():
    """Test a sample prediction"""
    print("🏎️ Testing prediction functionality...")
    
    try:
        # Import app components
        sys.path.append('.')
        from app import app
        
        # Test data
        test_data = {
            "grid": 1,
            "quali_position": 1, 
            "driver_podium_rate": 0.30,
            "constructor_podium_rate": 0.25,
            "year": 2024
        }
        
        with app.test_client() as client:
            response = client.post('/predict', 
                                 json=test_data,
                                 content_type='application/json')
            
            if response.status_code == 200:
                result = response.get_json()
                print(f"✅ Prediction: {result['prediction']}")
                print(f"✅ Probability: {result['probability_podium']}%")
                return True
            else:
                print(f"❌ Prediction failed: {response.status_code}")
                return False
                
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")
        return False

def main():
    """Run all verification checks"""
    print("🏁 F1 Prediction System - Deployment Verification")
    print("=" * 60)
    
    checks = [
        ("File Structure", verify_files),
        ("Model Loading", verify_models), 
        ("Data Files", verify_data),
        ("Dependencies", verify_dependencies),
        ("Prediction Test", test_prediction)
    ]
    
    results = []
    
    for name, check_func in checks:
        print(f"\n{name}:")
        print("-" * 30)
        success = check_func()
        results.append((name, success))
    
    print("\n" + "=" * 60)
    print("📋 VERIFICATION SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{name:<20} {status}")
        if not success:
            all_passed = False
    
    print("=" * 60)
    
    if all_passed:
        print("🎉 ALL CHECKS PASSED - READY FOR DEPLOYMENT!")
        print("\n🚀 Next steps:")
        print("1. git add .")
        print("2. git commit -m 'Production-ready F1 prediction system'")
        print("3. git push origin main")
        print("4. python app.py  # Start local server")
        return 0
    else:
        print("❌ SOME CHECKS FAILED - FIX ISSUES BEFORE DEPLOYMENT")
        return 1

if __name__ == "__main__":
    exit(main())