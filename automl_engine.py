
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import warnings
warnings.filterwarnings("ignore")


def train_automl(df, target_column):

    # 1. Check target column
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist!"
        )

    # 2. Remove rows with missing target values
    df = df.dropna(subset=[target_column]).copy()

    # 3. Separate features and target
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    if y.nunique() < 2:
        raise ValueError(
            "The target column must contain at least "
            "two different classes."
        )

    # 4. Identify column types
    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    all_categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Drop categorical columns with excessive unique values
    CATEGORICAL_CARDINALITY_LIMIT = 50

    categorical_columns = [
        column for column in all_categorical_columns
        if X[column].nunique() <= CATEGORICAL_CARDINALITY_LIMIT
    ]

    dropped_high_cardinality_columns = [
        column for column in all_categorical_columns
        if column not in categorical_columns
    ]

    # 5. Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # 6. Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    # 7. Combine preprocessing
    preprocessor = ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            numerical_columns
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_columns
        )
    ])

    # 8. Check target class distribution
    class_counts = y.value_counts()

    if class_counts.min() >= 2:
        stratify_value = y
    else:
        stratify_value = None

    # 9. Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_value
    )

    # 10. Define ML models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            random_state=42
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5
        )
    }

    # 11. Train and evaluate models
    results = []
    trained_models = {}
    predictions = {}

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        print("Training:", name)

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        trained_models[name] = pipeline
        predictions[name] = y_pred

        print("Accuracy :", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall   :", round(recall, 4))
        print("F1 Score :", round(f1, 4))

    # 12. Create results dataframe
    results_df = pd.DataFrame(results)

    # 13. Select best model using F1 Score
    evaluation_metric = "F1 Score"

    best_model_row = results_df.loc[
        results_df[evaluation_metric].idxmax()
    ]

    best_model_name = best_model_row["Model"]
    best_model = trained_models[best_model_name]
    best_predictions = predictions[best_model_name]

    # 14. Generate confusion matrix
    cm = confusion_matrix(y_test, best_predictions)

    # 15. Calculate missing values
    missing_values = df.isnull().sum()

    # 16. Return results to Streamlit
    return {
        "results_df": results_df,
        "trained_models": trained_models,
        "predictions": predictions,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_predictions": best_predictions,
        "X_test": X_test,
        "y_test": y_test,
        "confusion_matrix": cm,
        "target_distribution": y.value_counts(),
        "missing_values": missing_values,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "dropped_high_cardinality_columns":
            dropped_high_cardinality_columns,
        "evaluation_metric": evaluation_metric
    }
