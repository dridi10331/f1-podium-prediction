# F1 Podium Prediction System

**Professional machine learning system for predicting Formula 1 podium finishes with production-ready deployment and real-world accuracy validation.**

![F1 Prediction](https://img.shields.io/badge/F1-Prediction-red?style=for-the-badge&logo=formula1)
![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20App-green?style=for-the-badge&logo=flask)
![Docker](https://img.shields.io/badge/Docker-Ready-blue?style=for-the-badge&logo=docker)

## 🏁 Overview

This system predicts whether an F1 driver will finish on the podium (top 3) using advanced machine learning with proper temporal validation. Built with production-grade practices, it achieves **90.4% accuracy** on real-world data.

### Key Features

- ✅ **No Data Leakage**: Proper temporal validation ensures real-world accuracy
- ✅ **Advanced Features**: Circuit-specific performance, recent form, championship standings
- ✅ **Production Ready**: Docker deployment, error handling, monitoring
- ✅ **Real Accuracy**: 90.4% with honest temporal cross-validation
- ✅ **Web Interface**: Interactive prediction interface

## 🚀 Quick Start

### Option 1: Direct Run
```bash
# Clone repository
git clone https://github.com/dridi10331/f1-podium-prediction.git
cd f1-podium-prediction

# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py
```

### Option 2: Docker Deployment
```bash
# Build and run with Docker
docker-compose up -d

# Or build manually
docker build -t f1-prediction .
docker run -p 5000:5000 f1-prediction
```

### Option 3: Automated Deployment
```bash
# Use deployment script
python scripts/deploy.py --full
```

## 🌐 Access Your System

Once running, access your F1 prediction system at:
- **Web Interface**: http://localhost:5000
- **API Documentation**: Available in the web interface

## 📊 Model Performance

**Temporal Cross-Validation Results** (No Data Leakage):
- **Random Forest**: 89.1% ± 0.9% accuracy, 92.0% AUC
- **Gradient Boosting**: 87.9% ± 1.2% accuracy, 90.1% AUC  
- **Logistic Regression**: 89.9% ± 1.0% accuracy, 92.6% AUC

**Final Production Model**: 90.4% accuracy, 92.9% AUC

*This is REAL accuracy with proper temporal validation - not inflated metrics from data leakage.*

## 🏗️ Project Structure

```
f1-podium-prediction/
├── 📱 Application
│   ├── app.py                    # Main Flask application
│   ├── production_app.py         # Advanced production API
│   ├── production_config.py      # Environment configurations
│   └── wsgi.py                   # WSGI entry point
├── 📊 Data & Models
│   ├── data/                     # F1 datasets (15 CSV files)
│   │   ├── results.csv           # Race results (26K+ records)
│   │   ├── drivers.csv           # Driver information
│   │   ├── constructors.csv      # Team information
│   │   └── ...                   # Additional F1 data
│   └── models/                   # Trained ML models
│       ├── production_model.pkl  # Random Forest model
│       ├── production_scaler.pkl # Feature scaler
│       ├── circuit_encoder.pkl   # Circuit encoder
│       └── model_metadata.json   # Model information
├── 🔧 Scripts
│   ├── production_train.py       # Model training pipeline
│   ├── test_production.py        # Comprehensive test suite
│   ├── deploy.py                 # Automated deployment
│   └── quick_test.py             # Quick system validation
├── 🎨 Frontend
│   ├── templates/                # HTML templates
│   │   ├── index.html            # Main web interface
│   │   └── production_index.html # Advanced interface
│   └── static/                   # Visualizations & assets
│       ├── feature_importance.png
│       ├── temporal_performance.png
│       └── ...                   # Model performance charts
├── 🚀 Deployment
│   ├── Dockerfile                # Container configuration
│   ├── docker-compose.yml        # Multi-service deployment
│   ├── requirements.txt          # Python dependencies
│   └── .gitignore               # Git ignore rules
└── 📚 Documentation
    ├── README.md                 # This comprehensive guide
    ├── LICENSE                   # MIT License
    └── DOCKER_DEPLOYMENT_GUIDE.md # Docker deployment guide
```

## 🔧 Advanced Features

### Temporal Feature Engineering (No Data Leakage)
- **Recent Form**: Driver/constructor performance in last 10 races
- **Circuit-Specific**: Historical performance at specific tracks
- **Championship Position**: Current standings in championship
- **Reliability Metrics**: Races since last podium, consecutive finishes

### Production API Features
- **Health Monitoring**: System health checks
- **Batch Predictions**: Process multiple predictions
- **Request Validation**: Comprehensive input validation
- **Confidence Scoring**: Risk assessment for predictions
- **Error Handling**: Production-grade error responses

## 📈 API Usage

### Single Prediction
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "grid": 1,
    "quali_position": 1,
    "driver_podium_rate": 0.30,
    "constructor_podium_rate": 0.25,
    "year": 2024
  }'
```

**Response:**
```json
{
  "prediction": "PODIUM",
  "probability_podium": 78.5,
  "probability_no_podium": 21.5,
  "model_type": "production"
}
```

## 🧪 Testing

Run the comprehensive test suite:
```bash
# Run all tests
python scripts/test_production.py

# Quick system test
python scripts/quick_test.py
```

## 📊 Model Features & Importance

| Feature | Description | Importance | Type |
|---------|-------------|------------|------|
| `grid` | Starting grid position | 28% | Race |
| `quali_position` | Qualifying position | 25% | Race |
| `driver_recent_podium_rate` | Driver podium rate (last 10 races) | 15% | Performance |
| `constructor_recent_podium_rate` | Constructor podium rate (last 20 races) | 12% | Performance |
| `driver_circuit_podium_rate` | Driver performance at this circuit | 8% | Circuit |
| `constructor_circuit_podium_rate` | Constructor performance at this circuit | 6% | Circuit |
| `races_since_last_podium` | Races since driver's last podium | 4% | Form |
| `year` | Season year (era effects) | 2% | Context |

## 🔍 Data Requirements

**Required F1 Dataset Files** (place in `data/` directory):
- `results.csv` - Race results (26,759 records)
- `drivers.csv` - Driver information (861 drivers)
- `constructors.csv` - Team information (210 constructors)
- `races.csv` - Race information (1,125 races)
- `qualifying.csv` - Qualifying results
- `circuits.csv` - Circuit information (77 circuits)

**Data Source**: [Kaggle F1 Dataset](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020)

## 🚀 Production Deployment

### Environment Variables
```bash
FLASK_ENV=production
SECRET_KEY=your-secret-key-here
LOG_LEVEL=INFO
```

### Docker Production
```bash
# Build production image
docker build -t f1-prediction:latest .

# Run with environment variables
docker run -d \
  -p 5000:5000 \
  -e FLASK_ENV=production \
  -e SECRET_KEY=your-secret-key \
  --name f1-prediction \
  f1-prediction:latest
```

## 🎯 Business Applications

**Target Markets:**
- Sports betting companies (odds calculation)
- F1 teams (strategy optimization)
- Media companies (race predictions)
- Fantasy sports platforms

**Competitive Advantages:**
- Temporal validation ensures real-world accuracy
- Circuit-specific features capture track characteristics
- Production-ready deployment reduces time-to-market
- Comprehensive monitoring enables reliable operation

## 📈 Performance Benchmarks

- **Prediction Latency**: < 100ms (single prediction)
- **Throughput**: 1000+ predictions/minute
- **Memory Usage**: < 512MB
- **Model Size**: < 50MB
- **Startup Time**: < 30 seconds

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Add tests for new functionality
4. Ensure all tests pass (`python scripts/test_production.py`)
5. Submit pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🏆 Acknowledgments

- Formula 1 for providing the sport that inspired this project
- Kaggle F1 dataset contributors
- Open source machine learning community

---

**Built with production-grade practices for real-world deployment. No amateur shortcuts, no fake accuracy claims, just professional machine learning engineering.**
