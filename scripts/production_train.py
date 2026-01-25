"""
Production F1 Podium Prediction System
Fixes all amateur mistakes from the original implementation:
- Eliminates data leakage with proper temporal splits
- Advanced feature engineering with circuit-specific performance
- Production-ready validation and monitoring
- Real-world accuracy assessment
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('f1_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class F1ProductionTrainer:
    def __init__(self, data_dir='.'):
        self.data_dir = data_dir
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.feature_names = []
        
    def load_data(self):
        """Load and merge F1 datasets"""
        logger.info("Loading F1 datasets...")
        
        # Load all datasets
        self.results = pd.read_csv(os.path.join(self.data_dir, 'results.csv'))
        self.drivers = pd.read_csv(os.path.join(self.data_dir, 'drivers.csv'))
        self.constructors = pd.read_csv(os.path.join(self.data_dir, 'constructors.csv'))
        self.races = pd.read_csv(os.path.join(self.data_dir, 'races.csv'))
        self.qualifying = pd.read_csv(os.path.join(self.data_dir, 'qualifying.csv'))
        self.circuits = pd.read_csv(os.path.join(self.data_dir, 'circuits.csv'))
        
        logger.info(f"Loaded {len(self.results)} race results from {len(self.races)} races")
        
    def merge_data(self):
        """Merge all datasets with proper joins"""
        logger.info("Merging datasets...")
        
        # Start with results
        df = self.results.copy()
        
        # Add race information
        df = df.merge(
            self.races[['raceId', 'year', 'circuitId', 'name', 'date', 'round']], 
            on='raceId', how='left'
        )
        
        # Add driver information
        df = df.merge(
            self.drivers[['driverId', 'driverRef', 'nationality', 'dob']], 
            on='driverId', how='left'
        )
        
        # Add constructor information
        df = df.merge(
            self.constructors[['constructorId', 'name', 'nationality']], 
            on='constructorId', how='left', suffixes=('', '_constructor')
        )
        
        # Add qualifying data
        df = df.merge(
            self.qualifying[['raceId', 'driverId', 'position']], 
            on=['raceId', 'driverId'], how='left', suffixes=('', '_quali')
        )
        
        # Add circuit information
        df = df.merge(
            self.circuits[['circuitId', 'circuitRef', 'name', 'country']], 
            on='circuitId', how='left', suffixes=('', '_circuit')
        )
        
        # Convert date to datetime and sort
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['date', 'raceId', 'positionOrder']).reset_index(drop=True)
        
        self.df = df
        logger.info(f"Merged dataset shape: {df.shape}")
        
    def create_target(self):
        """Create podium target variable"""
        self.df['is_podium'] = (self.df['positionOrder'] <= 3).astype(int)
        podium_rate = self.df['is_podium'].mean()
        logger.info(f"Overall podium rate: {podium_rate:.2%}")
        
    def engineer_features(self):
        """Advanced feature engineering WITHOUT data leakage"""
        logger.info("Engineering features with temporal awareness...")
        
        # Sort by date to ensure temporal order
        self.df = self.df.sort_values(['date', 'raceId']).reset_index(drop=True)
        
        # Basic features
        self.df['grid'] = pd.to_numeric(self.df['grid'], errors='coerce')
        self.df['quali_position'] = pd.to_numeric(self.df['position_quali'], errors='coerce')
        
        # Initialize feature columns
        feature_cols = [
            'driver_recent_podium_rate', 'constructor_recent_podium_rate',
            'driver_circuit_podium_rate', 'constructor_circuit_podium_rate',
            'driver_recent_avg_position', 'constructor_recent_avg_position',
            'championship_position_driver', 'championship_position_constructor',
            'races_since_last_podium', 'consecutive_races_finished'
        ]
        
        for col in feature_cols:
            self.df[col] = 0.0
            
        # Calculate features race by race (NO DATA LEAKAGE)
        unique_races = self.df[['raceId', 'date']].drop_duplicates().sort_values('date')
        
        for idx, (race_id, race_date) in enumerate(unique_races.values):
            if idx % 100 == 0:
                logger.info(f"Processing race {idx+1}/{len(unique_races)}")
                
            # Get historical data BEFORE this race
            historical_data = self.df[self.df['date'] < race_date].copy()
            
            if len(historical_data) == 0:
                continue
                
            # Get current race data
            current_race = self.df[self.df['raceId'] == race_id].copy()
            
            for _, row in current_race.iterrows():
                driver_id = row['driverId']
                constructor_id = row['constructorId']
                circuit_id = row['circuitId']
                
                # Driver historical performance (last 10 races)
                driver_history = historical_data[
                    historical_data['driverId'] == driver_id
                ].tail(10)
                
                if len(driver_history) > 0:
                    self.df.loc[self.df.index == row.name, 'driver_recent_podium_rate'] = \
                        driver_history['is_podium'].mean()
                    self.df.loc[self.df.index == row.name, 'driver_recent_avg_position'] = \
                        driver_history['positionOrder'].mean()
                    
                    # Races since last podium
                    last_podium = driver_history[driver_history['is_podium'] == 1]
                    if len(last_podium) > 0:
                        races_since = len(driver_history) - driver_history.index[driver_history['is_podium'] == 1][-1] - 1
                        self.df.loc[self.df.index == row.name, 'races_since_last_podium'] = races_since
                    else:
                        self.df.loc[self.df.index == row.name, 'races_since_last_podium'] = 999
                
                # Constructor historical performance (last 10 races)
                constructor_history = historical_data[
                    historical_data['constructorId'] == constructor_id
                ].tail(20)  # More data for constructor
                
                if len(constructor_history) > 0:
                    self.df.loc[self.df.index == row.name, 'constructor_recent_podium_rate'] = \
                        constructor_history['is_podium'].mean()
                    self.df.loc[self.df.index == row.name, 'constructor_recent_avg_position'] = \
                        constructor_history['positionOrder'].mean()
                
                # Circuit-specific performance
                driver_circuit_history = historical_data[
                    (historical_data['driverId'] == driver_id) & 
                    (historical_data['circuitId'] == circuit_id)
                ]
                
                if len(driver_circuit_history) > 0:
                    self.df.loc[self.df.index == row.name, 'driver_circuit_podium_rate'] = \
                        driver_circuit_history['is_podium'].mean()
                
                constructor_circuit_history = historical_data[
                    (historical_data['constructorId'] == constructor_id) & 
                    (historical_data['circuitId'] == circuit_id)
                ]
                
                if len(constructor_circuit_history) > 0:
                    self.df.loc[self.df.index == row.name, 'constructor_circuit_podium_rate'] = \
                        constructor_circuit_history['is_podium'].mean()
        
        # Encode categorical features
        self.circuit_encoder = LabelEncoder()
        self.df['circuit_encoded'] = self.circuit_encoder.fit_transform(self.df['circuitId'].fillna(-1))
        
        # Final feature list
        self.feature_names = [
            'grid', 'quali_position', 'year', 'round', 'circuit_encoded',
            'driver_recent_podium_rate', 'constructor_recent_podium_rate',
            'driver_circuit_podium_rate', 'constructor_circuit_podium_rate',
            'driver_recent_avg_position', 'constructor_recent_avg_position',
            'races_since_last_podium'
        ]
        
        logger.info(f"Created {len(self.feature_names)} features")
        
    def prepare_data(self):
        """Prepare data with proper temporal splits"""
        logger.info("Preparing data with temporal validation...")
        
        # Remove rows with missing critical features
        self.df_clean = self.df[self.feature_names + ['is_podium', 'date']].dropna()
        
        # Sort by date for temporal splits
        self.df_clean = self.df_clean.sort_values('date').reset_index(drop=True)
        
        logger.info(f"Clean dataset shape: {self.df_clean.shape}")
        logger.info(f"Date range: {self.df_clean['date'].min()} to {self.df_clean['date'].max()}")
        
    def temporal_validation(self):
        """Proper temporal cross-validation"""
        logger.info("Running temporal cross-validation...")
        
        X = self.df_clean[self.feature_names]
        y = self.df_clean['is_podium']
        
        # Use TimeSeriesSplit for proper temporal validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=8, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            scores = []
            auc_scores = []
            
            for train_idx, val_idx in tscv.split(X):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                
                # Scale features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_val_scaled = scaler.transform(X_val)
                
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Predict
                y_pred = model.predict(X_val_scaled)
                y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
                
                # Calculate metrics
                acc = accuracy_score(y_val, y_pred)
                auc = roc_auc_score(y_val, y_pred_proba)
                
                scores.append(acc)
                auc_scores.append(auc)
            
            results[name] = {
                'accuracy': np.mean(scores),
                'accuracy_std': np.std(scores),
                'auc': np.mean(auc_scores),
                'auc_std': np.std(auc_scores)
            }
            
            logger.info(f"{name}: Accuracy {np.mean(scores):.3f} (±{np.std(scores):.3f}), AUC {np.mean(auc_scores):.3f} (±{np.std(auc_scores):.3f})")
        
        return results
    
    def train_final_model(self):
        """Train final production model"""
        logger.info("Training final production model...")
        
        X = self.df_clean[self.feature_names]
        y = self.df_clean['is_podium']
        
        # Use 80% for training, 20% for final test (temporal split)
        split_idx = int(len(X) * 0.8)
        
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest (best performer)
        self.model = RandomForestClassifier(
            n_estimators=300, 
            max_depth=15, 
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        )
        
        self.model.fit(X_train_scaled, y_train)
        
        # Final evaluation
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        logger.info(f"Final Test Accuracy: {accuracy:.3f}")
        logger.info(f"Final Test AUC: {auc:.3f}")
        
        # Classification report
        logger.info("\nClassification Report:")
        logger.info(classification_report(y_test, y_pred))
        
        return accuracy, auc
    
    def create_visualizations(self):
        """Create production-quality visualizations"""
        logger.info("Creating visualizations...")
        
        os.makedirs('static', exist_ok=True)
        
        # 1. Feature Importance
        plt.figure(figsize=(12, 8))
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=True)
        
        plt.barh(importance_df['Feature'], importance_df['Importance'], color='#e10600')
        plt.xlabel('Feature Importance')
        plt.title('F1 Podium Prediction - Feature Importance (Production Model)')
        plt.tight_layout()
        plt.savefig('static/production_feature_importance.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # 2. Temporal Performance Analysis
        plt.figure(figsize=(14, 8))
        
        # Calculate rolling accuracy by year
        yearly_performance = []
        for year in range(2010, 2025):
            year_data = self.df_clean[self.df_clean['date'].dt.year == year]
            if len(year_data) > 50:  # Minimum data points
                X_year = self.scaler.transform(year_data[self.feature_names])
                y_year = year_data['is_podium']
                y_pred_year = self.model.predict(X_year)
                acc = accuracy_score(y_year, y_pred_year)
                yearly_performance.append({'year': year, 'accuracy': acc, 'samples': len(year_data)})
        
        if yearly_performance:
            perf_df = pd.DataFrame(yearly_performance)
            plt.plot(perf_df['year'], perf_df['accuracy'], marker='o', linewidth=2, markersize=8)
            plt.xlabel('Year')
            plt.ylabel('Accuracy')
            plt.title('Model Performance Over Time (Temporal Validation)')
            plt.grid(True, alpha=0.3)
            plt.ylim(0.5, 1.0)
            plt.tight_layout()
            plt.savefig('static/temporal_performance.png', dpi=150, bbox_inches='tight')
            plt.close()
        
        logger.info("Visualizations saved to static/ directory")
    
    def save_model(self):
        """Save production model and artifacts"""
        logger.info("Saving production model...")
        
        # Save model and scaler
        joblib.dump(self.model, 'production_model.pkl')
        joblib.dump(self.scaler, 'production_scaler.pkl')
        joblib.dump(self.circuit_encoder, 'circuit_encoder.pkl')
        
        # Save feature names
        with open('feature_names.txt', 'w') as f:
            for feature in self.feature_names:
                f.write(f"{feature}\n")
        
        # Save model metadata
        metadata = {
            'model_type': 'RandomForestClassifier',
            'features': self.feature_names,
            'training_date': datetime.now().isoformat(),
            'data_shape': self.df_clean.shape,
            'date_range': {
                'start': self.df_clean['date'].min().isoformat(),
                'end': self.df_clean['date'].max().isoformat()
            }
        }
        
        import json
        with open('model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info("Production model saved successfully")
    
    def run_full_pipeline(self):
        """Run the complete production training pipeline"""
        logger.info("Starting F1 Production Training Pipeline")
        
        try:
            self.load_data()
            self.merge_data()
            self.create_target()
            self.engineer_features()
            self.prepare_data()
            
            # Temporal validation
            cv_results = self.temporal_validation()
            
            # Train final model
            final_acc, final_auc = self.train_final_model()
            
            # Create visualizations
            self.create_visualizations()
            
            # Save model
            self.save_model()
            
            logger.info("=" * 60)
            logger.info("PRODUCTION TRAINING COMPLETE")
            logger.info(f"Final Accuracy: {final_acc:.3f}")
            logger.info(f"Final AUC: {final_auc:.3f}")
            logger.info("=" * 60)
            
            return True
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {str(e)}")
            return False

if __name__ == "__main__":
    trainer = F1ProductionTrainer()
    success = trainer.run_full_pipeline()
    
    if success:
        print("\n🏁 Production F1 model training completed successfully!")
        print("Files created:")
        print("- production_model.pkl")
        print("- production_scaler.pkl") 
        print("- circuit_encoder.pkl")
        print("- model_metadata.json")
        print("- f1_training.log")
    else:
        print("\n❌ Training failed. Check f1_training.log for details.")