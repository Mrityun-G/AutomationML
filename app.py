import streamlit as st # pyright: ignore[reportMissingImports]
import pandas as pd
import matplotlib.pyplot as plt

from automl_engine import train_automl


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AutoML System",
    page_icon="🤖",
    layout="wide"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "results" not in st.session_state:
    st.session_state.results = None

if "selected_model" not in st.session_state:
    st.session_state.selected_model = None


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main-title {
    text-align: center;
    font-size: 35px;
    font-weight: bold;
    margin-bottom: 25px;
}

.section-title {
    font-size: 22px;
    font-weight: bold;
    margin-top: 15px;
}

.best-score {
    padding: 20px;
    border: 2px solid #4CAF50;
    border-radius: 10px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🤖 AutoML Classification System</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# CSV FILE INPUT
# --------------------------------------------------

st.subheader("📁 Path of CSV File")

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)


if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset loaded successfully!")

    st.write(
        f"**Rows:** {df.shape[0]}  |  "
        f"**Columns:** {df.shape[1]}"
    )

    # --------------------------------------------------
    # TARGET COLUMN
    # --------------------------------------------------

    target_column = st.selectbox(
        "Select Target Column",
        df.columns
    )

    target_class_count = df[target_column].nunique()

    high_cardinality_target = target_class_count > 20

    if high_cardinality_target:

        st.warning(
            f"⚠️ '{target_column}' has {target_class_count} unique values. "
            "This looks more like an ID, timestamp, or continuous column "
            "than a classification target — training on it will be very "
            "slow (or effectively unusable) since a separate class is "
            "created per unique value. Pick a column with a small number "
            "of categories instead (e.g. a severity/label column)."
        )

    else:

        st.caption(
            f"Target has {target_class_count} classes."
        )

    # --------------------------------------------------
    # MODEL BUTTONS
    # --------------------------------------------------

    st.subheader("🤖 Machine Learning Models")

    model_names = [
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting",
        "KNN"
    ]

    model_columns = st.columns(4)

    for index, model_name in enumerate(model_names):

        with model_columns[index]:

            if st.button(
                model_name,
                use_container_width=True
            ):

                st.session_state.selected_model = model_name

    # --------------------------------------------------
    # TRAIN BUTTON
    # --------------------------------------------------

    st.markdown("---")

    confirm_high_cardinality = True

    if high_cardinality_target:

        confirm_high_cardinality = st.checkbox(
            f"I understand '{target_column}' has {target_class_count} "
            "classes and want to train anyway."
        )

    train_button = st.button(
        "🚀 Train All Models",
        use_container_width=True,
        disabled=high_cardinality_target and not confirm_high_cardinality
    )

    if train_button:

        with st.spinner("Training models..."):

            try:

                results = train_automl(
                    df,
                    target_column
                )

                st.session_state.results = results

                st.session_state.selected_model = (
                    results["best_model_name"]
                )

                st.success(
                    "All models trained successfully!"
                )

            except Exception as error:

                st.error(
                    f"Training failed: {error}"
                )


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if st.session_state.results is not None:

    results = st.session_state.results

    results_df = results["results_df"]

    best_model_name = results["best_model_name"]

    best_score = results_df.loc[
        results_df["Model"] == best_model_name,
        "F1 Score"
    ].iloc[0]

    selected_model = st.session_state.selected_model

    if selected_model is None:

        selected_model = best_model_name

    # --------------------------------------------------
    # MAIN TABS
    # --------------------------------------------------

    tab_records, tab_table, tab_plot, tab_steps = st.tabs([
        "📄 Records",
        "📊 Table",
        "📈 Plot",
        "⚙️ Processing Steps"
    ])

    # --------------------------------------------------
    # RECORDS TAB
    # --------------------------------------------------

    with tab_records:

        st.subheader("Dataset Records")

        st.dataframe(
            df,
            use_container_width=True
        )

        st.write("### Dataset Information")

        information = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str),
            "Missing Values": df.isnull().sum().values
        })

        st.dataframe(
            information,
            use_container_width=True
        )

    # --------------------------------------------------
    # TABLE TAB
    # --------------------------------------------------

    with tab_table:

        st.subheader("Model Performance Table")

        st.dataframe(
            results_df.style.format({
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1 Score": "{:.4f}"
            }),
            use_container_width=True
        )

        st.subheader("Selected Model")

        st.info(
            f"Selected Model: {selected_model}"
        )

        selected_result = results_df[
            results_df["Model"] == selected_model
        ]

        st.dataframe(
            selected_result,
            use_container_width=True
        )

    # --------------------------------------------------
    # PLOT TAB
    # --------------------------------------------------

    with tab_plot:

        st.subheader("📊 Visualizations")

        visualization = st.radio(
            "Select Visualization",
            [
                "Histogram",
                "Bar Chart",
                "Model Performance Graph",
                "Confusion Matrix"
            ],
            horizontal=True
        )

        # ----------------------------------------------
        # HISTOGRAM
        # ----------------------------------------------

        if visualization == "Histogram":

            st.write("### Numerical Column Histogram")

            numerical_columns = df.select_dtypes(
                include=["number"]
            ).columns.tolist()

            if len(numerical_columns) > 0:

                selected_column = st.selectbox(
                    "Select Numerical Column",
                    numerical_columns
                )

                fig, ax = plt.subplots(
                    figsize=(10, 5)
                )

                ax.hist(
                    df[selected_column].dropna(),
                    bins=20
                )

                ax.set_title(
                    f"Histogram of {selected_column}"
                )

                ax.set_xlabel(selected_column)
                ax.set_ylabel("Frequency")

                st.pyplot(fig)

                plt.close(fig)

            else:

                st.warning(
                    "No numerical columns available."
                )

        # ----------------------------------------------
        # BAR CHART
        # ----------------------------------------------

        elif visualization == "Bar Chart":

            st.write("### Target Variable Distribution")

            target_distribution = results[
                "target_distribution"
            ]

            fig, ax = plt.subplots(
                figsize=(10, 5)
            )

            target_distribution.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title(
                "Target Variable Distribution"
            )

            ax.set_xlabel("Class")
            ax.set_ylabel("Number of Samples")

            st.pyplot(fig)

            plt.close(fig)

        # ----------------------------------------------
        # MODEL PERFORMANCE GRAPH
        # ----------------------------------------------

        elif visualization == "Model Performance Graph":

            st.write("### Model Performance")

            metrics = [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ]

            graph_data = results_df.set_index(
                "Model"
            )[metrics]

            fig, ax = plt.subplots(
                figsize=(12, 6)
            )

            graph_data.plot(
                kind="bar",
                ax=ax
            )

            ax.set_title(
                "Machine Learning Model Performance"
            )

            ax.set_xlabel("Model")
            ax.set_ylabel("Score")
            ax.set_ylim(0, 1)

            plt.xticks(rotation=0)
            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

        # ----------------------------------------------
        # CONFUSION MATRIX
        # ----------------------------------------------

        elif visualization == "Confusion Matrix":

            st.write(
                f"### Confusion Matrix - {selected_model}"
            )

            model = results[
                "trained_models"
            ][selected_model]

            X_test = results["X_test"]
            y_test = results["y_test"]

            predictions = model.predict(X_test)

            from sklearn.metrics import (
                confusion_matrix,
                ConfusionMatrixDisplay
            )

            cm = confusion_matrix(
                y_test,
                predictions
            )

            fig, ax = plt.subplots(
                figsize=(8, 6)
            )

            display = ConfusionMatrixDisplay(
                confusion_matrix=cm
            )

            display.plot(
                ax=ax
            )

            ax.set_title(
                f"Confusion Matrix - {selected_model}"
            )

            st.pyplot(fig)

            plt.close(fig)

    # --------------------------------------------------
    # PROCESSING STEPS TAB
    # --------------------------------------------------

    with tab_steps:

        st.subheader("⚙️ Processing Steps")

        st.markdown("""
        1. Load the CSV dataset.
        2. Select the target column.
        3. Remove rows with missing target values.
        4. Separate features and target.
        5. Identify numerical and categorical columns.
        6. Handle missing numerical values.
        7. Handle missing categorical values.
        8. Scale numerical features.
        9. Encode categorical features.
        10. Split the dataset into training and testing data.
        11. Train all machine learning models.
        12. Calculate Accuracy, Precision, Recall, and F1 Score.
        13. Select the model with the highest F1 Score.
        14. Display graphs and the confusion matrix.
        """)

        st.write("### Numerical Columns")

        st.write(
            results["numerical_columns"]
        )

        st.write("### Categorical Columns")

        st.write(
            results["categorical_columns"]
        )

        dropped_columns = results.get(
            "dropped_high_cardinality_columns", []
        )

        if dropped_columns:

            st.write("### Excluded Columns (too many unique values)")

            st.caption(
                "These columns were dropped before training because "
                "one-hot encoding them would create one column per "
                "unique value, making training extremely slow without "
                "adding useful signal (they look like IDs, timestamps, "
                "or free text)."
            )

            st.write(dropped_columns)

    # --------------------------------------------------
    # BEST SCORE SECTION
    # --------------------------------------------------

    st.markdown("---")

    st.subheader("🏆 Best Model Result")

    score_column_1, score_column_2 = st.columns(2)

    with score_column_1:

        st.metric(
            "Best Model",
            best_model_name
        )

    with score_column_2:

        st.metric(
            "Best F1 Score",
            f"{best_score:.4f}"
        )