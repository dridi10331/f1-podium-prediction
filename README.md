# F1 Podium Prediction

Predict if a Formula 1 driver will finish on the podium (top 3) using Machine Learning.

## About

This project uses historical F1 data (1950-2024) to predict podium finishes. Built with Random Forest classifier and deployed as a Flask web app with interactive interface.

## Dataset

- 26,759 race results
- 861 drivers
- 1,125 races
- 75 seasons of F1 data

## Features

| Feature | Description | Importance |
|---------|-------------|------------|
| quali_position | Qualifying position | 33% |
| grid | Starting grid position | 30% |
| driver_podium_rate | Driver's historical podium rate | 13% |
| constructor_podium_rate | Team's historical podium rate | 12% |
| year | Season year | 11% |

## Results

| Model | CV Accuracy |
|-------|-------------|
| Logistic Regression | 89.82% |
| Decision Tree | 90.02% |
| Random Forest | 89.60% |

Test Accuracy: 90.19%

## Web Interface

![F1 Prediction Interface](static/feature_importance.png)

## How to Run

```bash
pip install -r requirements.txt
python train.py    # Train the model
python app.py      # Run the web app
```

Open: http://127.0.0.1:5000

## API

**POST /predict**
```json
{
  "grid": 1,
  "quali_position": 1,
  "driver_podium_rate": 0.45,
  "constructor_podium_rate": 0.40,
  "year": 2024
}
```

**Response:**
```json
{
  "prediction": "PODIUM",
  "probability_podium": 79.5,
  "probability_no_podium": 20.5
}
```

## Files

```
f1 prediction/
├── train.py          # Training with cross-validation
├── app.py            # Flask web app
├── model.pkl         # Saved model
├── scaler.pkl        # Saved scaler
├── templates/        # HTML interface
├── static/           # Visualizations
└── *.csv             # F1 datasets
```

## What I Learned

- Merging multiple datasets (6 CSVs)
- Feature engineering from historical data
- Cross-validation (5-fold)
- Building interactive web interface
- Data visualization with matplotlib/seaborn
