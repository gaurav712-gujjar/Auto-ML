import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠ XGBoost not installed. Run: pip install xgboost")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("⚠ LightGBM not installed. Run: pip install lightgbm")

from sklearn.metrics import accuracy_score, f1_score

import joblib
import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")


class AutoML:

    def __init__(self, file_path, target):
        self.df = pd.read_csv(file_path)
        self.target = target
        self.results = []

    # ---------------- DROP UNNECESSARY COLUMNS ----------------
    def drop_unnecessary_columns(self, X, missing_threshold=0.9, id_patterns=None):
        """
        Remove columns that won't contribute to model training:
        1. Single-value (zero variance)
        2. ID-like columns (by name pattern or near-100% unique string values)
        3. High-missing columns (> missing_threshold)
        4. Duplicate columns
        5. Low-variance numeric columns (std < 0.01)
        """
        id_patterns = id_patterns or ["id", "_id", "index", "uuid", "name", "url", "email"]
        cols_to_drop = []

        # 1. Single-value columns
        single_val = [c for c in X.columns if X[c].nunique() <= 1]
        cols_to_drop.extend(single_val)

        # 2. ID-like columns (string cols with name pattern OR >95% unique values)
        id_cols = [
            c for c in X.select_dtypes("object").columns
            if any(p in c.lower() for p in id_patterns)
            or X[c].nunique() / len(X) > 0.95
        ]
        cols_to_drop.extend(id_cols)

        # 3. High-missing columns
        high_missing = [c for c in X.columns if X[c].isnull().mean() > missing_threshold]
        cols_to_drop.extend(high_missing)

        # 4. Duplicate columns
        dup_cols = [c for c in X.columns[X.T.duplicated()] if c not in cols_to_drop]
        cols_to_drop.extend(dup_cols)

        # 5. Low-variance numeric columns
        num_cols = X.select_dtypes(include=np.number).columns
        low_var = [c for c in num_cols if X[c].std() < 0.01 and c not in cols_to_drop]
        cols_to_drop.extend(low_var)

        cols_to_drop = list(set(cols_to_drop))
        X = X.drop(columns=cols_to_drop)

        if cols_to_drop:
            print(f"\n🗑  Dropped {len(cols_to_drop)} unnecessary column(s): {cols_to_drop}")
        else:
            print("\n✔ No unnecessary columns found")

        print(f"📋 Remaining columns ({len(X.columns)}): {list(X.columns)}\n")
        return X

    # ---------------- PREPROCESS ----------------
    def preprocess(self):

        X = self.df.drop(columns=[self.target])
        y = self.df[self.target].copy()

        # Always encode target — ensures clean integers for XGBoost/LightGBM
        self.label_encoder = LabelEncoder()
        y = pd.Series(
            self.label_encoder.fit_transform(y.astype(str)),
            index=y.index,
            dtype=int
        )
        print(f"🔢 Target encoded: {dict(enumerate(self.label_encoder.classes_))}")

        # Remove unnecessary columns before anything else
        X = self.drop_unnecessary_columns(X)

        self.problem_type = "classification"

        num_cols = X.select_dtypes(include=np.number).columns
        cat_cols = X.select_dtypes(include="object").columns

        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler())
        ])

        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        self.preprocessor = ColumnTransformer([
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols)
        ])

        return train_test_split(X, y, test_size=0.2, random_state=42)

    # ---------------- MODEL LIST ----------------
    def get_models(self):

        models = {
            "LogisticRegression": LogisticRegression(max_iter=2000),
            "DecisionTree": DecisionTreeClassifier(),
            "RandomForest": RandomForestClassifier(),
            "GradientBoosting": GradientBoostingClassifier(),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC()
        }

        if XGBOOST_AVAILABLE:
            models["XGBoost"] = XGBClassifier(
                eval_metric="logloss",
                verbosity=0,
                random_state=42
            )

        if LIGHTGBM_AVAILABLE:
            models["LightGBM"] = LGBMClassifier(
                verbose=-1,
                random_state=42
            )

        return models

    # ---------------- PARAM GRIDS ----------------
    def get_param_grid(self, name):

        grids = {
            "LogisticRegression": {
                "model__C": [0.1, 1, 10]
            },
            "DecisionTree": {
                "model__max_depth": [3, 5, 10]
            },
            "RandomForest": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 10]
            },
            "GradientBoosting": {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [3, 5]
            },
            "KNN": {
                "model__n_neighbors": [3, 5, 7]
            },
            "SVM": {
                "model__C": [0.5, 1, 10]
            },
            "XGBoost": {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [3, 5]
            },
            "LightGBM": {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__num_leaves": [31, 63]
            }
        }

        return grids.get(name, None)

    # ---------------- TRAIN SINGLE MODEL ----------------
    def train_model(self, name, model, X_train, y_train):

        pipeline = Pipeline([
            ("preprocessor", self.preprocessor),
            ("model", model)
        ])

        param_grid = self.get_param_grid(name)

        if param_grid:

            search = GridSearchCV(
                pipeline,
                param_grid,
                cv=3,
                scoring="accuracy",
                n_jobs=-1
            )

            search.fit(X_train, y_train)
            return search.best_estimator_

        else:
            pipeline.fit(X_train, y_train)
            return pipeline

    # ---------------- RUN AUTO ML ----------------
    def run(self):

        X_train, X_test, y_train, y_test = self.preprocess()

        models = self.get_models()

        best_score = -1
        best_model = None
        best_name = None

        print("\n🚀 Starting AutoML Training...\n")

        for name, model in models.items():

            print(f"✔ Training {name}...")

            trained_model = self.train_model(name, model, X_train, y_train)

            y_pred = trained_model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="weighted")

            cv_score = cross_val_score(
                trained_model,
                X_train,
                y_train,
                cv=3,
                scoring="accuracy"
            ).mean()

            self.results.append([name, acc, f1, cv_score])

            print(f"{name} done | ACC: {acc:.3f} | F1: {f1:.3f} | CV: {cv_score:.3f}")

            if cv_score > best_score:
                best_score = cv_score
                best_model = trained_model
                best_name = name

        # ---------------- RESULTS ----------------
        self.results_df = pd.DataFrame(
            self.results,
            columns=["Model", "Accuracy", "F1", "CV_Score"]
        )

        print("\n📊 RESULTS TABLE")
        print(self.results_df)

        print("\n🏆 BEST MODEL:", best_name)
        print("🎯 BEST CV SCORE:", best_score)

        # ---------------- SAVE MODEL ----------------
        # print("\n📌 Current working directory:", os.getcwd())

        BASE_DIR = os.path.abspath(os.path.join(os.getcwd()))
        MODEL_DIR = os.path.join(BASE_DIR, "models")
        os.makedirs(MODEL_DIR, exist_ok=True)

        model_path = os.path.join(MODEL_DIR, "best_model.pkl")
        joblib.dump(best_model, model_path)

        print("\n💾 MODEL SAVED AT:")
        print(model_path)