import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PowerTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from sklearn.metrics import (
    r2_score, mean_squared_error,
    accuracy_score, f1_score
)

class AutoML:

    def __init__(self, file_path, target):
        self.df = pd.read_csv(file_path)
        self.target = target
        self.results = []

    # ---------------- PREPROCESS ----------------
    def preprocess(self):

        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]

        self.problem_type = "classification" if y.dtype == "object" or y.nunique() < 20 else "regression"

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

    # ---------------- MODELS ----------------
    def get_models(self):

        if self.problem_type == "regression":
            return {
                "LinearRegression": LinearRegression(),
                "DecisionTree": DecisionTreeRegressor(),
                "RandomForest": RandomForestRegressor(),
                "KNN": KNeighborsRegressor()
            }

        else:
            return {
                "LogisticRegression": LogisticRegression(max_iter=1000),
                "DecisionTree": DecisionTreeClassifier(),
                "RandomForest": RandomForestClassifier(),
                "NaiveBayes": GaussianNB(),
                "SVM": SVC(),
                "KNN": KNeighborsClassifier()
            }

    # ---------------- TRAIN ALL ----------------
    def run(self):

        X_train, X_test, y_train, y_test = self.preprocess()

        models = self.get_models()

        best_score = -np.inf
        best_model = None
        best_name = None

        for name, model in models.items():

            pipeline = Pipeline([
                ("preprocessor", self.preprocessor),
                ("model", model)
            ])

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            if self.problem_type == "regression":

                r2 = r2_score(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))

                self.results.append([name, r2, rmse])

                score = r2  # best = highest R2

            else:

                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred, average="weighted")

                self.results.append([name, acc, f1])

                score = acc  # best = highest accuracy

            print(f"{name} done | score = {score}")

            if score > best_score:
                best_score = score
                best_model = pipeline
                best_name = name

        # results table
        if self.problem_type == "regression":
            self.results_df = pd.DataFrame(self.results, columns=["Model", "R2", "RMSE"])
        else:
            self.results_df = pd.DataFrame(self.results, columns=["Model", "Accuracy", "F1"])

        print("\nRESULTS TABLE")
        print(self.results_df)

        print("\nBEST MODEL:", best_name)

        # save model
        import pickle
        with open("best_model.pkl", "wb") as f:
            pickle.dump(best_model, f)

        print("\nSaved: best_model.pkl")


pipeline = AutoML(
    file_path="Attrition - Attrition.csv",
    target="Attrition"
)

pipeline.run()