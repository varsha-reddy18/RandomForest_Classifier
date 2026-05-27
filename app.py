import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="Random Forest Classifier",
    page_icon="❤️",
    layout="wide"
)

# ======================================
# LOAD CSS
# ======================================

def load_css(file_name):

    with open(file_name) as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

load_css("style.css")

# ======================================
# LOAD DATA
# ======================================

df = pd.read_csv(
    "data/heart.csv"
)

# ======================================
# FEATURES & TARGET
# ======================================

X = df.drop(
    "target",
    axis=1
)

y = df["target"]

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================
# LOAD SCALER
# ======================================

scaler = joblib.load(
    "models/scaler.pkl"
)

# ======================================
# SCALE DATA
# ======================================

X_train = scaler.transform(X_train)

X_test = scaler.transform(X_test)

# ======================================
# HEADER
# ======================================

st.markdown("""
<div class="main-header">

<h1>❤️ Random Forest Classifier</h1>

<p>
Heart Disease Prediction using Machine Learning
</p>

</div>
""", unsafe_allow_html=True)

# ======================================
# SIDEBAR
# ======================================

st.sidebar.title("⚙️ Hyperparameters")

n_estimators = st.sidebar.slider(
    "Number of Trees",
    10,
    500,
    100
)

criterion = st.sidebar.selectbox(
    "Criterion",
    [
        "gini",
        "entropy",
        "log_loss"
    ]
)

max_depth = st.sidebar.slider(
    "Max Depth",
    1,
    50,
    10
)

min_samples_split = st.sidebar.slider(
    "Min Samples Split",
    2,
    20,
    2
)

min_samples_leaf = st.sidebar.slider(
    "Min Samples Leaf",
    1,
    20,
    1
)

max_features = st.sidebar.selectbox(
    "Max Features",
    [
        "sqrt",
        "log2",
        None
    ]
)

bootstrap = st.sidebar.selectbox(
    "Bootstrap",
    [
        True,
        False
    ]
)

# ======================================
# MODEL
# ======================================

model = RandomForestClassifier(
    n_estimators=n_estimators,
    criterion=criterion,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    max_features=max_features,
    bootstrap=bootstrap,
    random_state=42
)

# ======================================
# TRAIN MODEL
# ======================================

model.fit(
    X_train,
    y_train
)

# ======================================
# PREDICTIONS
# ======================================

y_pred = model.predict(X_test)

# ======================================
# METRICS
# ======================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

# ======================================
# PREDICTION SECTION
# ======================================

st.sidebar.markdown("---")

st.sidebar.title("❤️ Heart Prediction")

feature_inputs = []

for col in X.columns:

    value = st.sidebar.slider(
        col,
        float(df[col].min()),
        float(df[col].max()),
        float(df[col].mean())
    )

    feature_inputs.append(value)

# ======================================
# PREDICT BUTTON
# ======================================

if st.sidebar.button("Predict Heart Disease"):

    input_data = np.array([feature_inputs])

    input_scaled = scaler.transform(
        input_data
    )

    prediction = model.predict(
        input_scaled
    )[0]

    result = (
        "Heart Disease Detected"
        if prediction == 1
        else "No Heart Disease"
    )

    st.sidebar.markdown(
        f"""
        <div class="prediction-box">

        Prediction Result

        <br><br>

        <h2>{result}</h2>

        </div>
        """,
        unsafe_allow_html=True
    )

# ======================================
# NAVIGATION
# ======================================

section = st.radio(
    "📌 Navigation",
    [
        "Dashboard",
        "Dataset Overview",
        "Visualizations",
        "Evaluation Metrics"
    ],
    horizontal=True
)

# ======================================
# DASHBOARD
# ======================================

if section == "Dashboard":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📊 Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Rows",
        df.shape[0]
    )

    c2.metric(
        "Columns",
        df.shape[1]
    )

    c3.metric(
        "Classes",
        len(df["target"].unique())
    )

    c4.metric(
        "Accuracy",
        f"{accuracy:.2f}"
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    # ==================================
    # HEATMAP
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🔥 Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(12,8))

    sns.heatmap(
        df.corr(),
        cmap="RdPu"
    )

    st.pyplot(fig)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ======================================
# DATASET OVERVIEW
# ======================================

elif section == "Dataset Overview":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        df.head(10)
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📈 Statistical Summary")

    st.dataframe(
        df.describe()
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ======================================
# VISUALIZATIONS
# ======================================

elif section == "Visualizations":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("❤️ Age Distribution")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.histplot(
        df["age"],
        kde=True,
        color="deeppink"
    )

    st.pyplot(fig)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    # ==================================
    # SCATTER PLOT
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📊 Age vs Cholesterol")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.scatterplot(
        x=df["age"],
        y=df["chol"],
        hue=df["target"]
    )

    st.pyplot(fig)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

# ======================================
# EVALUATION METRICS
# ======================================

elif section == "Evaluation Metrics":

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("📈 Model Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{accuracy:.2f}"
    )

    c2.metric(
        "Precision",
        f"{precision:.2f}"
    )

    c3.metric(
        "Recall",
        f"{recall:.2f}"
    )

    c4.metric(
        "F1 Score",
        f"{f1:.2f}"
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    # ==================================
    # CONFUSION MATRIX
    # ==================================

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.subheader("🧩 Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig, ax = plt.subplots(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="RdPu"
    )

    st.pyplot(fig)

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )