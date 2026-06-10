# AutoML Pipeline

A lightweight automated machine learning pipeline built in Python. Point it at any CSV file, specify your target column, and it handles everything — data cleaning, preprocessing, model training, hyperparameter tuning, and saving the best model.

---

## Features

- Automatic removal of unnecessary columns
- Full preprocessing pipeline (encoding, scaling, imputation)
- Trains and compares 8 classification models
- Hyperparameter tuning with GridSearchCV
- Evaluates using Accuracy, F1 Score, and Cross-Validation Score
- Saves the best model as a `.pkl` file

---

## Tech Stack

| Library | Usage |
|---|---|
| Python | Core language |
| scikit-learn | Pipelines, preprocessing, GridSearchCV, evaluation |
| XGBoost | Gradient boosted trees |
| LightGBM | Fast and efficient boosting |
| pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| joblib | Model serialization |

---

## Installation

```bash
# Clone the repo
git clone https://github.com/gaurav712-gujjar/AutoML.git
cd AutoML

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux

# Install dependencies
pip install scikit-learn xgboost lightgbm pandas numpy joblib
```
---

## Usage

```python
from automl import AutoML

pipeline = AutoML("your_data.csv", target="TargetColumnName")
pipeline.run()
```

---

## How It Works

### 1. Column Cleaning
Before any training, the pipeline automatically drops:
- Columns with a single unique value (zero variance)
- ID-like columns matched by name pattern (`id`, `uuid`, `email`, etc.) or >95% unique string values
- Columns with more than 90% missing values
- Duplicate columns
- Numeric columns with near-zero variance (std < 0.01)

### 2. Preprocessing
- Numeric features: mean imputation + StandardScaler
- Categorical features: most-frequent imputation + OneHotEncoder
- Target column: LabelEncoder (handles string labels like `Yes/No`)

### 3. Models Trained
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors
- Support Vector Machine
- XGBoost
- LightGBM

### 4. Tuning & Evaluation
Each model is tuned using `GridSearchCV` with 3-fold cross-validation. Final evaluation uses:
- **Accuracy** — on held-out test set (20%)
- **F1 Score** — weighted, handles class imbalance
- **CV Score** — mean cross-validation accuracy on training set

The model with the best CV Score is selected as the winner.

### 5. Output
The best model is saved to:
```
models/best_model.pkl
```

---

## Example Output

```
Target encoded: {0: 'No', 1: 'Yes'}
Dropped 3 unnecessary columns: ['EmployeeCount', 'Over18', 'StandardHours']

Starting AutoML Training...

LogisticRegression  | ACC: 0.905 | F1: 0.888 | CV: 0.873
DecisionTree        | ACC: 0.867 | F1: 0.812 | CV: 0.839
RandomForest        | ACC: 0.874 | F1: 0.832 | CV: 0.855
GradientBoosting    | ACC: 0.874 | F1: 0.840 | CV: 0.867
KNN                 | ACC: 0.857 | F1: 0.806 | CV: 0.838
SVM                 | ACC: 0.895 | F1: 0.863 | CV: 0.851
XGBoost             | ACC: 0.867 | F1: 0.842 | CV: 0.863
LightGBM            | ACC: 0.884 | F1: 0.867 | CV: 0.859

BEST MODEL: LogisticRegression
BEST CV SCORE: 0.873

MODEL SAVED AT: D:\AutoML\models\best_model.pkl
```

---

## Project Structure

```
AutoML/
├── automl.py        # Main AutoML class
├── main.py          # Entry point
├── models/
│   └── best_model.pkl
└── README.md
```

---

## License

MIT