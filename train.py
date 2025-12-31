import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

script_dir = os.path.dirname(os.path.abspath(__file__))

# ============================================
# 1. LOAD DATA
# ============================================
print("=" * 50)
print("1. LOADING DATA")
print("=" * 50)

results = pd.read_csv(os.path.join(script_dir, 'results.csv'))
drivers = pd.read_csv(os.path.join(script_dir, 'drivers.csv'))
constructors = pd.read_csv(os.path.join(script_dir, 'constructors.csv'))
races = pd.read_csv(os.path.join(script_dir, 'races.csv'))
qualifying = pd.read_csv(os.path.join(script_dir, 'qualifying.csv'))

print(f"Results: {results.shape}")
print(f"Drivers: {drivers.shape}")
print(f"Races: {races.shape}")

# ============================================
# 2. MERGE DATA
# ============================================
print("\n" + "=" * 50)
print("2. MERGING DATA")
print("=" * 50)

df = results.merge(races[['raceId', 'year', 'circuitId', 'name']], on='raceId', how='left')
df = df.merge(drivers[['driverId', 'nationality', 'dob']], on='driverId', how='left')
df = df.merge(constructors[['constructorId', 'name', 'nationality']], 
              on='constructorId', how='left', suffixes=('', '_constructor'))
df = df.merge(qualifying[['raceId', 'driverId', 'position']], 
              on=['raceId', 'driverId'], how='left', suffixes=('', '_quali'))

print(f"Merged data: {df.shape}")

# ============================================
# 3. CREATE TARGET
# ============================================
print("\n" + "=" * 50)
print("3. CREATING TARGET")
print("=" * 50)

df['is_podium'] = (df['positionOrder'] <= 3).astype(int)
print(f"Podium rate: {df['is_podium'].mean():.2%}")

# ============================================
# 4. FEATURE ENGINEERING
# ============================================
print("\n" + "=" * 50)
print("4. FEATURE ENGINEERING")
print("=" * 50)

df['grid'] = pd.to_numeric(df['grid'], errors='coerce')
df['quali_position'] = pd.to_numeric(df['position_quali'], errors='coerce')
df['driver_podium_rate'] = df.groupby('driverId')['is_podium'].transform('mean')
df['constructor_podium_rate'] = df.groupby('constructorId')['is_podium'].transform('mean')
df['year'] = df['year'].astype(int)

features = ['grid', 'quali_position', 'driver_podium_rate', 'constructor_podium_rate', 'year']
print(f"Features: {features}")

# ============================================
# 5. PREPARE DATA
# ============================================
print("\n" + "=" * 50)
print("5. PREPARING DATA")
print("=" * 50)

df_clean = df[features + ['is_podium']].dropna()
X = df_clean[features]
y = df_clean['is_podium']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ============================================
# 6. CROSS-VALIDATION
# ============================================
print("\n" + "=" * 50)
print("6. CROSS-VALIDATION")
print("=" * 50)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Logistic Regression': LogisticRegression(max_iter=500),
    'Decision Tree': DecisionTreeClassifier(max_depth=5),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
}

cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')
    cv_results[name] = scores
    print(f"{name}: {scores.mean():.2%} (+/- {scores.std():.2%})")

# ============================================
# 7. TRAIN BEST MODEL
# ============================================
print("\n" + "=" * 50)
print("7. TRAINING BEST MODEL (Random Forest)")
print("=" * 50)

rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
print(f"Test Accuracy: {rf_acc:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# ============================================
# 8. VISUALIZATIONS
# ============================================
print("\n" + "=" * 50)
print("8. CREATING VISUALIZATIONS")
print("=" * 50)

# Create figures directory
fig_dir = os.path.join(script_dir, 'static')
os.makedirs(fig_dir, exist_ok=True)

# 1. Feature Importance
plt.figure(figsize=(10, 6))
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=True)

plt.barh(importance_df['Feature'], importance_df['Importance'], color='#e10600')
plt.xlabel('Importance')
plt.title('Feature Importance for F1 Podium Prediction')
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'feature_importance.png'), dpi=100)
plt.close()
print("Saved: feature_importance.png")

# 2. Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', 
            xticklabels=['No Podium', 'Podium'],
            yticklabels=['No Podium', 'Podium'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'confusion_matrix.png'), dpi=100)
plt.close()
print("Saved: confusion_matrix.png")

# 3. Cross-Validation Scores
plt.figure(figsize=(10, 6))
cv_df = pd.DataFrame(cv_results)
cv_df.boxplot()
plt.ylabel('Accuracy')
plt.title('Cross-Validation Scores (5-Fold)')
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'cv_scores.png'), dpi=100)
plt.close()
print("Saved: cv_scores.png")

# 4. Grid Position vs Podium Rate
plt.figure(figsize=(12, 6))
grid_podium = df_clean.groupby('grid')['is_podium'].mean() * 100
plt.bar(grid_podium.index[:20], grid_podium.values[:20], color='#e10600')
plt.xlabel('Starting Grid Position')
plt.ylabel('Podium Rate (%)')
plt.title('Podium Rate by Starting Grid Position')
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'grid_vs_podium.png'), dpi=100)
plt.close()
print("Saved: grid_vs_podium.png")

# ============================================
# 9. SAVE MODEL
# ============================================
print("\n" + "=" * 50)
print("9. SAVING MODEL")
print("=" * 50)

joblib.dump(rf, os.path.join(script_dir, 'model.pkl'))
joblib.dump(scaler, os.path.join(script_dir, 'scaler.pkl'))
print("Model and scaler saved!")

print("\n" + "=" * 50)
print("DONE!")
print("=" * 50)
