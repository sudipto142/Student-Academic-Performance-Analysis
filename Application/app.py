
# Student Academic Performance Dashboard

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression


# Project Paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "Dataset" / "student_performance_cleaned.csv"
MODEL_PATH = BASE_DIR / "Results" / "Evaluation" / "model_comparison.csv"
KMEANS_PATH = BASE_DIR / "Results" / "kmeans_cluster_analysis.csv"
RULES_PATH = BASE_DIR / "Results" / "association_rules.csv"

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


# Train Models Without Loading Old Pickle Files
@st.cache_resource
def train_models(data):

    X = data.drop(columns=["Performance_Category"])
    y = data["Performance_Category"]

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Preprocessing for Decision Tree
    tree_transformers = []

    if numeric_features:
        tree_transformers.append(
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median"))
                ]),
                numeric_features
            )
        )

    if categorical_features:
        tree_transformers.append(
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]),
                categorical_features
            )
        )

    tree_preprocessor = ColumnTransformer(
        transformers=tree_transformers
    )

    # Preprocessing for Logistic Regression
    logistic_transformers = []

    if numeric_features:
        logistic_transformers.append(
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]),
                numeric_features
            )
        )

    if categorical_features:
        logistic_transformers.append(
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore"))
                ]),
                categorical_features
            )
        )

    logistic_preprocessor = ColumnTransformer(
        transformers=logistic_transformers
    )

    # Decision Tree Pipeline
    decision_tree = Pipeline([
        ("preprocessor", tree_preprocessor),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ])

    # Logistic Regression Pipeline
    logistic = Pipeline([
        ("preprocessor", logistic_preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    decision_tree.fit(X, y)
    logistic.fit(X, y)

    return decision_tree, logistic


decision_tree_model, logistic_model = train_models(model_data)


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

        metric_columns = [
            col for col in
            ["Accuracy", "Precision", "Recall", "F1_Score"]
            if col in results.columns
        ]

        if metric_columns:
            metric_data = results.set_index("Model")[metric_columns]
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

    feature_columns = model_data.drop(
        columns=["Performance_Category"]
    ).columns

    input_values = {}

    with st.form("student_prediction_form"):

        columns = st.columns(2)

        for i, column in enumerate(feature_columns):

            with columns[i % 2]:

                series = model_data[column]

                if pd.api.types.is_numeric_dtype(series):

                    minimum = float(series.min())
                    maximum = float(series.max())
                    default = float(series.median())

                    input_values[column] = st.number_input(
                        column,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        step=1.0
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
