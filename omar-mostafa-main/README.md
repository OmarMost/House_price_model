# House Price Prediction

A machine learning project to predict house prices using advanced regression techniques.

## Overview

This project analyzes a dataset of 800 houses to build a robust price prediction model. We compare 10 different regression algorithms, perform hyperparameter tuning on XGBoost, and achieve a **90% accuracy** (predictions within 20% of actual price).

## Key Features

- **Data Preprocessing:** Handling missing values and removing outliers.
- **Feature Engineering:** Creating influential features like `house_age`, `years_since_renovation`, and `area_per_room`.
- **Model Comparisons:** Evaluating Linear Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM, and more.
- **Optimization:** Hyperparameter tuning using RandomizedSearchCV.

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1. Clone the repository:

   ```bash
   git clone <repository-url>
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Option 1: Run the Pipeline Script

Execute the full end-to-end pipeline (preprocessing -> training -> evaluation) with a single command:

```bash
python run_pipeline.py
```

This will generate:

- `model_comparison.png`
- `feature_importance.png`
- Console output with RMSE, R2, and Accuracy scores.

### Option 2: Interactive Jupyter Notebook

Open `house_price_prediction.ipynb` in Jupyter/VS Code for a step-by-step walkthrough with detailed code comments and visualizations.

## Results

| Model | RMSE | Accuracy (<20%) |
|-------|------|-----------------|
| **Tuned XGBoost** | **83,124** | **90.00%** |
| Gradient Boosting | 85,979 | 87.50% |
| Linear Regression | 91,138 | 86.88% |

*The Tuned XGBoost model significantly outperforms the baseline, demonstrating the value of hyperparameter optimization.*

## Dataset Columns

1. `house_id` - Unique identifier
2. `area_sqft` - Total living area
3. `bedrooms` / `bathrooms` - Count
4. `year_built` / `renovation_year` - Age indicators
5. `neighborhood` - Categorical quality score (A-E)
... and more.
