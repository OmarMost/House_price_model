
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# Surpress warnings
warnings.filterwarnings('ignore')

def run_pipeline():
    print("Loading dataset...")
    try:
        df = pd.read_excel('house_price_dataset.xlsx')
    except FileNotFoundError:
        print("Error: house_price_dataset.xlsx not found.")
        return

    print("Preprocessing data...")
    df_clean = df.copy()
    
    # Handle Missing Values
    df_clean['basement_sqft'] = df_clean['basement_sqft'].fillna(0)
    df_clean['renovation_year'] = df_clean['renovation_year'].fillna(0)
    
    # Feature Engineering
    current_year = 2026
    df_clean['house_age'] = current_year - df_clean['year_built']
    df_clean['was_renovated'] = (df_clean['renovation_year'] > 0).astype(int)
    df_clean['years_since_renovation'] = df_clean['renovation_year'].apply(lambda x: current_year - x if x > 0 else 0)
    df_clean['total_rooms'] = df_clean['bedrooms'] + df_clean['bathrooms']
    df_clean['area_per_room'] = df_clean['area_sqft'] / df_clean['total_rooms']
    df_clean['lot_to_house_ratio'] = df_clean['lot_size_sqft'] / df_clean['area_sqft']
    
    # categorical Encoding
    neighborhood_map = {'A': 5, 'B': 4, 'C': 3, 'D': 2, 'E': 1}
    energy_map = {'A': 4, 'B': 3, 'C': 2, 'D': 1}
    df_clean['neighborhood_enc'] = df_clean['neighborhood'].map(neighborhood_map)
    df_clean['energy_enc'] = df_clean['energy_efficiency'].map(energy_map)
    
    # Drop original categorical columns and ID
    df_clean = df_clean.drop(['neighborhood', 'energy_efficiency', 'house_id'], axis=1)
    
    # Split Data
    X = df_clean.drop('price', axis=1)
    y = df_clean['price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training models...")
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(random_state=42),
        "Lasso": Lasso(random_state=42),
        "ElasticNet": ElasticNet(random_state=42),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
        "XGBoost": xgb.XGBRegressor(objective='reg:squarederror', random_state=42),
        "LightGBM": lgb.LGBMRegressor(random_state=42, verbose=-1),
        "SVR": SVR()
    }
    
    results = []
    
    for name, model in models.items():
        # Use scaled data for linear models and SVR
        if name in ['Linear Regression', 'Ridge', 'Lasso', 'ElasticNet', 'SVR']:
            X_tr, X_te = X_train_scaled, X_test_scaled
        else:
            X_tr, X_te = X_train, X_test
            
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        accuracy = np.mean(np.abs((y_test - y_pred) / y_test) <= 0.20) * 100
        
        results.append({
            "Model": name,
            "RMSE": rmse,
            "MAE": mae,
            "R2 Score": r2,
            "MAPE (%)": mape,
            "Accuracy (within 20%)": accuracy
        })
        
    results_df = pd.DataFrame(results).sort_values(by="RMSE", ascending=True)
    
    print("\n--- Model Comparison Results ---")
    print(results_df.to_string(index=False))
    
    # Visualization
    print("\nSaving comparison plot to 'model_comparison.png'...")
    plt.figure(figsize=(12, 6))
    sns.barplot(x="RMSE", y="Model", data=results_df, palette="viridis")
    plt.title('Model Comparison by RMSE (Lower is Better)')
    plt.xlabel('Root Mean Squared Error (RMSE)')
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    
    # Hyperparameter Tuning for XGBoost
    print("\nTuning XGBoost...")
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9]
    }
    xgb_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
    random_search = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=param_grid,
        n_iter=20,
        scoring='neg_root_mean_squared_error',
        cv=5,
        verbose=1,
        random_state=42,
        n_jobs=-1
    )
    random_search.fit(X_train, y_train)
    
    print("Best XGBoost Parameters:", random_search.best_params_)
    
    best_model = random_search.best_estimator_
    y_final_pred = best_model.predict(X_test)
    final_rmse = np.sqrt(mean_squared_error(y_test, y_final_pred))
    final_r2 = r2_score(y_test, y_final_pred)
    final_accuracy = np.mean(np.abs((y_test - y_final_pred) / y_test) <= 0.20) * 100
    
    print(f"Final Tuned XGBoost RMSE: {final_rmse:.4f}")
    print(f"Final Tuned XGBoost R2 Score: {final_r2:.4f}")
    print(f"Final Tuned XGBoost Accuracy (within 20%): {final_accuracy:.2f}%")
    
    # Feature Importance
    print("Saving feature importance plot to 'feature_importance.png'...")
    feature_imp = pd.DataFrame({
        'Feature': X.columns,
        'Importance': best_model.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=feature_imp, palette='magma')
    plt.title('Feature Importance (XGBoost)')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("Done!")

if __name__ == "__main__":
    run_pipeline()
