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

    # --------------------------------------------------
    # 1. CHECK TARGET COLUMN
    # --------------------------------------------------

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist!"
        )

    # --------------------------------------------------
    # 2. REMOVE MISSING TARGET VALUES
    # --------------------------------------------------

    df = df.dropna(subset=[target_column]).copy()

    # --------------------------------------------------
    # 3. SEPARATE FEATURES AND TARGET
    # --------------------------------------------------

    X = df.drop(target_column, axis=1)
    y = df[target_column]

    if y.nunique() < 2:
        raise ValueError(
            "The target column must contain at least "
            "two different classes."
        )

    # --------------------------------------------------
    # 4. IDENTIFY COLUMN TYPES
    # --------------------------------------------------

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    all_categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # One-hot encoding a column with very high cardinality (e.g. an ID,
    # free-text field, or timestamp string like "17:02:00") creates one
    # dummy column per unique value. That blows up the feature matrix and
    # makes tree ensembles extremely slow without adding useful signal, so
    # such columns are dropped from the feature set instead of encoded.

    CATEGORICAL_CARDINALITY_LIMIT = 50

    categorical_columns = [
        column for column in all_categorical_columns
        if X[column].nunique() <= CATEGORICAL_CARDINALITY_LIMIT
    ]

    dropped_high_cardinality_columns = [
        column for column in all_categorical_columns
        if column not in categorical_columns
    ]

    # --------------------------------------------------
    # 5. NUMERICAL PIPELINE
    # --------------------------------------------------

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # --------------------------------------------------
    # 6. CATEGORICAL PIPELINE
    # --------------------------------------------------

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

    # --------------------------------------------------
    # 7. PREPROCESSOR
    # --------------------------------------------------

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

    # --------------------------------------------------
    # 8. CHECK TARGET CLASS DISTRIBUTION
    # --------------------------------------------------

    class_counts = y.value_counts()

    # If every class has at least 2 samples,
    # stratified splitting will be used.
    #
    # Otherwise, stratify will be disabled to
    # prevent the previous error.

    if class_counts.min() >= 2:

        stratify_value = y

    else:

        stratify_value = None

    # --------------------------------------------------
    # 9. TRAIN-TEST SPLIT
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_value
    )

    # --------------------------------------------------
    # 10. DEFINE MODELS
    # --------------------------------------------------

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

    # --------------------------------------------------
    # 11. TRAIN MODELS
    # --------------------------------------------------

    results = []

    trained_models = {}

    predictions = {}

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        print("Training:", name)

        # Train model
        pipeline.fit(X_train, y_train)

        # Make predictions
        y_pred = pipeline.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(
            y_test,
            y_pred
        )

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

        # Store results
        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        # Store trained pipeline
        trained_models[name] = pipeline

        # Store predictions
        predictions[name] = y_pred

        print("Accuracy :", round(accuracy, 4))
        print("Precision:", round(precision, 4)) # type: ignore
        print("Recall   :", round(recall, 4)) # type: ignore
        print("F1 Score :", round(f1, 4)) # type: ignore

    # --------------------------------------------------
    # 12. RESULTS DATAFRAME
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    # --------------------------------------------------
    # 13. SELECT BEST MODEL
    # --------------------------------------------------

    evaluation_metric = "F1 Score"

    best_model_row = results_df.loc[
        results_df[evaluation_metric].idxmax()
    ]

    best_model_name = best_model_row["Model"]

    best_model = trained_models[best_model_name]

    best_predictions = predictions[best_model_name]

    # --------------------------------------------------
    # 14. CONFUSION MATRIX
    # --------------------------------------------------

    cm = confusion_matrix(
        y_test,
        best_predictions
    )

    # --------------------------------------------------
    # 15. MISSING VALUES
    # --------------------------------------------------

    missing_values = df.isnull().sum()

    # --------------------------------------------------
    # 16. RETURN RESULTS TO STREAMLIT
    # --------------------------------------------------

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

        "dropped_high_cardinality_columns": dropped_high_cardinality_columns,

        "evaluation_metric": evaluation_metric
    }