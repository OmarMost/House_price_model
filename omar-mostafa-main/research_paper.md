# Comparative Analysis of Regression Models for House Price Prediction

## Abstract

This study evaluates the performance of ten different regression models for predicting house prices using a dataset of 800 property listings. The analysis encompasses data preprocessing, feature engineering, model training, evaluation, and hyperparameter tuning. The results demonstrate that ensemble learning techniques, specifically Gradient Boosting and XGBoost, significantly outperform traditional linear models. Statistical optimization of the XGBoost model yielded the highest predictive accuracy, achieving an R-squared score of 0.88 and a Root Mean Squared Error (RMSE) of approximately 83,124.

## 1. Introduction

Accurate real estate valuation is critical for buyers, sellers, and investors. This project aims to develop a robust machine learning pipeline to predict house prices based on various structural and locational attributes. By systematically comparing a diverse range of algorithms—from simple linear regression to complex ensemble methods—we identify the most effective modeling approach for this tabular dataset.

## 2. Methodology

### 2.1 Dataset Description

The analysis utilizes a dataset consisting of 800 entries with 18 original features. Key attributes include `sqft`, `bedrooms`, `bathrooms`, `neighborhood`, `year_built`, and `lot_sqft`.

### 2.2 Data Preprocessing

To ensure data quality and model compatibility, the following preprocessing steps were undertaken:

- **Missing Value Imputation**: Missing entries in `basement_sqft` were replaced with 0 (assuming no basement), and `renovation_year` with the building's original `year_built` (assuming no renovation).
- **Categorical Encoding**: Variables such as `neighborhood` and `energy_efficiency` were ordinally encoded to convert text labels into numerical formats suitable for regression algorithms.
- **Handling Outliers and Scaling**: `StandardScaler` was applied to features for distance-based models (Linear Regression, SVM, KNN) to prevent magnitude dominance.

### 2.3 Feature Engineering

Domain knowledge was applied to derive new, potentially predictive features:

- **`house_age`**: Current year minus `year_built`.
- **`was_renovated`**: Binary indicator of whether a property has been renovated.
- **`years_since_renovation`**: Time elapsed since the last renovation.
- **`total_rooms`**: Aggregate of bedrooms, bathrooms, and reception rooms.
- **`area_per_room`**: Average square footage per room.
- **`lot_to_house_ratio`**: Ratio of lot size to living area size.

### 2.4 Modeling Strategy

The dataset was split into training (80%) and testing (20%) sets. Ten distinct regression models were implemented and evaluated:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. ElasticNet
5. Decision Tree Regressor
6. Random Forest Regressor
7. Gradient Boosting Regressor
8. XGBoost Regressor
9. LightGBM Regressor
10. Support Vector Regressor (SVR)

## 3. Results

### 3.1 Model Comparison

All models were evaluated using Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and the R² Score. The baseline results on the test set are summarized below:

| Model | RMSE | MAE | R² Score | Accuracy (<20%) |
| :--- | :--- | :--- | :--- | :--- |
| **Gradient Boosting** | **85,979** | 68,600 | **0.870** | 87.50% |
| Random Forest | 89,471 | 71,499 | 0.859 | 81.88% |
| Linear Regression | 91,138 | 69,312 | 0.853 | 86.88% |
| Lasso | 91,138 | 69,311 | 0.853 | 86.88% |
| Ridge | 91,203 | 69,302 | 0.853 | 86.88% |
| LightGBM | 92,697 | 70,959 | 0.848 | 81.25% |
| XGBoost (Default) | 96,306 | 77,652 | 0.836 | 80.00% |
| ElasticNet | 114,533 | 85,498 | 0.769 | 76.25% |
| Decision Tree | 126,676 | 99,137 | 0.717 | 71.25% |
| SVR | 239,141 | 186,186 | -0.009 | 43.75% |

**Gradient Boosting** emerged as the top-performing base model, effectively capturing non-linear patterns in the data that simple linear models missed. The tree-based ensemble methods (Gradient Boosting, Random Forest) generally outperformed the linear regularized methods (Lasso, Ridge).

### 3.2 Hyperparameter Tuning

To further improve performance, we selected **XGBoost** for hyperparameter optimization using `RandomizedSearchCV`. We explored a parameter grid including `n_estimators`, `learning_rate`, `max_depth`, `subsample`, and `colsample_bytree`.

**Optimized Parameters:**

- `n_estimators`: 200
- `learning_rate`: 0.05
- `max_depth`: 3
- `subsample`: 0.9
- `colsample_bytree`: 0.8

**Final Tuned Performance:**

- **RMSE**: **83,124** (Improvement of ~2,800 over baseline Gradient Boosting)
- **R² Score**: **0.8781**
- **Accuracy (within 20%)**: **90.00%**

## 4. Discussion

The superior performance of Gradient Boosting and the tuned XGBoost model highlights the importance of using algorithms capable of modeling complex, non-linear feature interactions in real estate data.

- **Linearity vs. Non-linearity**: While Linear Regression performed respectably (R² ~0.85), it was surpassed by boosting methods, indicating that relationships between features like `sqft` or `house_age` and price are not strictly linear.
- **Impact of Tuning**: The default XGBoost model initially lagged behind simple Linear Regression. However, comprehensive hyperparameter tuning transformed it into the best-performing model, reducing RMSE by over 13,000 points.
- **SVR Performance**: Support Vector Regression failed to converge to a meaningful solution (negative R²), likely requiring significantly more intensive kernel tuning or sensitivity to outliers despite scaling.

## 5. Conclusion

This project successfully demonstrated the efficacy of machine learning comparisons for house price prediction. **XGBoost**, after hyperparameter tuning, provided the most accurate predictions with an RMSE of 83,124. For future work, we recommend collecting more data samples to further stabilize the model and experimenting with stacking ensemble techniques to potentially push the accuracy even higher.
