import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression

# -------- Load and Prepare Data --------
df = pd.read_csv("seg/chiku.csv")
df = pd.get_dummies(df, drop_first=True)
df = df.dropna()

# -------- Features and Target --------
X = df.drop("Glucose", axis=1)
y = df["Glucose"]

# -------- Feature Scaling --------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------- Feature Selection (Top 10) --------
selector = SelectKBest(score_func=f_regression, k=10)
X_selected = selector.fit_transform(X_scaled, y)
selected_features = X.columns[selector.get_support()]
print("✅ Top 10 Selected Features:", selected_features.tolist())

# Use selected features only
X = pd.DataFrame(X_selected, columns=selected_features)

# -------- Train-Test Split --------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------- Baseline Model --------
baseline = DummyRegressor(strategy='mean')
baseline.fit(X_train, y_train)
y_pred_dummy = baseline.predict(X_test)

print("\n🔹 Baseline Model (Mean Predictor):")
print(f"MAE: {mean_absolute_error(y_test, y_pred_dummy):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_dummy)):.2f}")
print(f"R² Score: {r2_score(y_test, y_pred_dummy):.2f}")

# -------- Model Configuration --------
models = {
    "Random Forest": {
        "model": RandomForestRegressor(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [10, 20],
            "min_samples_split": [2, 5]
        }
    },
    "Gradient Boosting": {
        "model": GradientBoostingRegressor(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5]
        }
    },
    "XGBoost": {
        "model": XGBRegressor(objective='reg:squarederror', random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5]
        }
    }
}

# -------- Train Models --------
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
best_models = {}
predictions = {}

for name, config in models.items():
    print(f"\n🔹 {name} - Grid Search + Cross-Validation")
    grid = GridSearchCV(config["model"], config["params"], cv=kfold, scoring='r2', n_jobs=-1)
    grid.fit(X_train, y_train)
    
    best_model = grid.best_estimator_
    best_models[name] = best_model
    y_pred = best_model.predict(X_test)
    predictions[name] = y_pred

    print(f"Best Params: {grid.best_params_}")
    print(f"Test MAE: {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
    print(f"Test R² Score: {r2_score(y_test, y_pred):.2f}")

    # Cross-validation R²
    cv_scores = cross_val_score(best_model, X, y, cv=kfold, scoring='r2')
    print(f"Cross-Val R²: {cv_scores.mean():.2f} ± {cv_scores.std():.2f}")

# -------- Ensemble Prediction --------
print("\n🔹 Ensemble (Average of Random Forest + Gradient Boosting)")
ensemble_pred = (predictions["Random Forest"] + predictions["Gradient Boosting"]) / 2
print(f"Ensemble MAE: {mean_absolute_error(y_test, ensemble_pred):.2f}")
print(f"Ensemble RMSE: {np.sqrt(mean_squared_error(y_test, ensemble_pred)):.2f}")
print(f"Ensemble R² Score: {r2_score(y_test, ensemble_pred):.2f}")







'''# -------- Feature Importance Plots --------
def plot_feature_importance(model, model_name):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        features = selected_features[indices][:10]
        values = importances[indices][:10]

        plt.figure(figsize=(8, 4))
        sns.barplot(x=values, y=features)
        plt.title(f"{model_name} - Top 10 Feature Importances")
        plt.tight_layout()
        plt.show()

for name in best_models:
    plot_feature_importance(best_models[name], name)

# -------- Correlation Heatmap --------
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Feature Correlation with Glucose")
plt.tight_layout()
plt.show()

# -------- Optional: Feature vs Target Plots --------
''''''show_scatter_plots = False  # Set to True if you want visual inspection

if show_scatter_plots:
    for col in selected_features:
        plt.figure()
        plt.scatter(X[col], y, alpha=0.5)
        plt.title(f"{col} vs Glucose")
        plt.xlabel(col)
        plt.ylabel("Glucose")
        plt.show()
'''


'''
# -------- Validation R² Score Plot --------
cv_results = {}

for name, model in best_models.items():
    cv_scores = cross_val_score(model, X, y, cv=kfold, scoring='r2')
    cv_results[name] = cv_scores

# Convert to DataFrame for Seaborn
cv_df = pd.DataFrame(cv_results)
cv_df = cv_df.melt(var_name='Model', value_name='R² Score')

# Plot using seaborn
plt.figure(figsize=(8, 6))
sns.boxplot(x='Model', y='R² Score', data=cv_df, palette='Set2')
plt.title('Cross-Validation R² Score Distribution')
plt.ylabel('R² Score')
plt.xlabel('Model')
plt.ylim(-1, 1)  # Adjust based on your data
plt.grid(True)
plt.tight_layout()
plt.show()



from sklearn.model_selection import validation_curve

# -------- Validation Curve Plot for Random Forest --------
param_range = [10, 50, 100, 150, 200, 250, 300]
train_scores, val_scores = validation_curve(
    RandomForestRegressor(random_state=42),
    X, y,
    param_name="n_estimators",
    param_range=param_range,
    cv=kfold,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

train_rmse = np.sqrt(-train_scores)
val_rmse = np.sqrt(-val_scores)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(param_range, train_rmse.mean(axis=1), label="Training RMSE", marker='o')
plt.plot(param_range, val_rmse.mean(axis=1), label="Validation RMSE", marker='o')
plt.fill_between(param_range,
                 train_rmse.mean(axis=1) - train_rmse.std(axis=1),
                 train_rmse.mean(axis=1) + train_rmse.std(axis=1),
                 alpha=0.2)
plt.fill_between(param_range,
                 val_rmse.mean(axis=1) - val_rmse.std(axis=1),
                 val_rmse.mean(axis=1) + val_rmse.std(axis=1),
                 alpha=0.2)
plt.title("Validation Curve: Random Forest (n_estimators)")
plt.xlabel("Number of Estimators")
plt.ylabel("Root Mean Squared Error (RMSE)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
'''