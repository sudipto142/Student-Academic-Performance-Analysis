
# Student Academic Performance Dashboard

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

# Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "Dataset" / "student_performance_cleaned.csv"
MODEL_PATH = BASE_DIR / "Results" / "Evaluation" / "model_comparison.csv"
KMEANS_PATH = BASE_DIR / "Results" / "kmeans_cluster_analysis.csv"
RULES_PATH = BASE_DIR / "Results" / "association_rules.csv"

MODEL_DIR = BASE_DIR / "Results" / "Models"

DECISION_TREE_PATH = MODEL_DIR / "decision_tree_model.pkl"
LOGISTIC_PATH = MODEL_DIR / "logistic_regression_model.pkl"

MODEL_DATA_PATH = BASE_DIR / "Dataset" / "student_performance_model.csv"


# Page Configuration
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

sns.set_theme(style="whitegrid")


# Load Dataset
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


df = load_data()


# Load Model Dataset
@st.cache_data
def load_model_data():
    return pd.read_csv(MODEL_DATA_PATH)


model_data = load_model_data()


# Load Saved Machine Learning Models
@st.cache_resource
def load_models():
    decision_tree = joblib.load(DECISION_TREE_PATH)
    logistic = joblib.load(LOGISTIC_PATH)
    return decision_tree, logistic


decision_tree_model, logistic_model = load_models()


# Dashboard Title
st.title("🎓 Student Academic Performance Analysis")

st.write(
    "An interactive dashboard for analyzing student "
    "academic performance using Data Warehouse and Data Mining techniques."
)

st.divider()


# Sidebar
st.sidebar.title("Dashboard Navigation")

section = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Gender Analysis",
        "School Analysis",
        "Machine Learning Results",
        "K-Means Clustering",
        "Association Rules",
        "Predict Student Performance"
    ]
)


# Overview Section
if section == "Overview":

    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", len(df))
    col2.metric("Total Attributes", 33)
    col3.metric("Average Final Grade", round(df["G3"].mean(), 2))
    col4.metric("Maximum Final Grade", df["G3"].max())

    st.subheader("Performance Category Distribution")

    performance_count = (
        df["Performance_Category"]
        .value_counts()
        .reindex(["Low", "Medium", "High"])
    )

    st.bar_chart(performance_count)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )


# Gender Analysis
elif section == "Gender Analysis":

    st.header("Male and Female Student Performance")

    gender_performance = pd.crosstab(
        df["sex"],
        df["Performance_Category"]
    ).reindex(
        index=["M", "F"],
        columns=["Low", "Medium", "High"],
        fill_value=0
    )

    st.subheader("Performance Category by Gender")

    st.bar_chart(gender_performance)

    average_grade = (
        df.groupby("sex")["G3"]
        .mean()
        .round(2)
    )

    st.subheader("Average Final Grade by Gender")

    st.bar_chart(average_grade)

    st.dataframe(
        gender_performance,
        use_container_width=True
    )


# School Analysis
elif section == "School Analysis":

    st.header("School-wise Student Performance")

    school_performance = pd.crosstab(
        [df["school"], df["sex"]],
        df["Performance_Category"]
    ).reindex(
        columns=["Low", "Medium", "High"],
        fill_value=0
    )

    school_chart = school_performance.copy()

    school_chart.index = [
        f"{school} - {'Male' if gender == 'M' else 'Female'}"
        for school, gender in school_chart.index
    ]

    st.subheader("School and Gender-wise Performance")

    st.bar_chart(school_chart)

    school_average = (
        df.groupby(["school", "sex"])["G3"]
        .mean()
        .round(2)
    )

    school_average.index = [
        f"{school} - {'Male' if gender == 'M' else 'Female'}"
        for school, gender in school_average.index
    ]

    st.subheader("Average Final Grade by School and Gender")

    st.bar_chart(school_average)

    st.subheader("Performance Data Table")

    st.dataframe(
        school_performance,
        use_container_width=True
    )


# Machine Learning Results
elif section == "Machine Learning Results":

    st.header("Machine Learning Model Comparison")

    if MODEL_PATH.exists():

        results = pd.read_csv(MODEL_PATH)

        st.dataframe(
            results,
            use_container_width=True
        )

        st.subheader("Model Accuracy Comparison")

        accuracy_data = results.set_index("Model")["Accuracy"]

        st.bar_chart(accuracy_data)

        st.subheader("Model Performance Metrics")

        metric_data = results.set_index("Model")[
            ["Accuracy", "Precision", "Recall", "F1_Score"]
        ]

        st.bar_chart(metric_data)

    else:
        st.warning("Model comparison file was not found.")


# K-Means Clustering
elif section == "K-Means Clustering":

    st.header("Student Clustering Analysis")

    if KMEANS_PATH.exists():

        cluster_data = pd.read_csv(KMEANS_PATH)

        st.subheader("Cluster Analysis")

        st.dataframe(
            cluster_data,
            use_container_width=True
        )

        if "Total_Students" in cluster_data.columns:

            st.subheader("Students in Each Cluster")

            st.bar_chart(
                cluster_data.set_index("Cluster")["Total_Students"]
            )

        if "Average_Grade" in cluster_data.columns:

            st.subheader("Average Grade by Cluster")

            st.bar_chart(
                cluster_data.set_index("Cluster")["Average_Grade"]
            )

    else:
        st.warning("K-Means cluster analysis file was not found.")


# Association Rules
elif section == "Association Rules":

    st.header("Apriori Association Rule Mining")

    if RULES_PATH.exists():

        rules = pd.read_csv(RULES_PATH)

        st.subheader("Generated Association Rules")

        st.write("Total Rules:", len(rules))

        if "lift" in rules.columns:

            rules = rules.sort_values(
                by="lift",
                ascending=False
            )

        st.dataframe(
            rules,
            use_container_width=True
        )

    else:
        st.warning("Association rules file was not found.")


# Predict Student Performance
elif section == "Predict Student Performance":

    st.header("Predict Student Performance")

    st.write(
        "Enter the student information below "
        "to predict the academic performance category."
    )

    # Get all input features
    feature_columns = model_data.drop(
        columns=["Performance_Category"]
    ).columns

    input_values = {}

    # Student Input Form
    with st.form("student_prediction_form"):

        columns = st.columns(2)

        for i, column in enumerate(feature_columns):

            with columns[i % 2]:

                series = model_data[column]

                if pd.api.types.is_numeric_dtype(series):

                    minimum = int(series.min())
                    maximum = int(series.max())
                    default = int(round(series.median()))

                    input_values[column] = st.number_input(
                        column,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=1
                    )

                else:

                    options = sorted(
                        series.dropna().astype(str).unique().tolist()
                    )

                    input_values[column] = st.selectbox(
                        column,
                        options
                    )

        model_choice = st.selectbox(
            "Select Machine Learning Model",
            ["Decision Tree", "Logistic Regression"]
        )

        predict_button = st.form_submit_button(
            "Predict Performance"
        )

    # Generate Prediction
    # IMPORTANT: This block stays inside the prediction section.
    if predict_button:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        if model_choice == "Decision Tree":

            prediction = decision_tree_model.predict(input_df)[0]

        else:

            prediction = logistic_model.predict(input_df)[0]

        st.success(
            f"Predicted Performance Category: {prediction}"
        )


# Footer
st.divider()

st.caption(
    "Student Academic Performance Analysis and Prediction "
    "Using Data Warehouse and Data Mining Techniques"
)
