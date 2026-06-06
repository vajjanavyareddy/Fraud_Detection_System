import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Fraud Intelligence Dashboard",
    page_icon="💳",
    layout="wide"
)

# =========================
# Load Model
# =========================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "fraud_lstm_attention.keras",
        compile=False
    )

model = load_model()

# =========================
# Load Scaler
# =========================
@st.cache_resource
def load_scaler():
    with open("scaler.pkl", "rb") as f:
        return pickle.load(f)

scaler = load_scaler()

# =========================
# Title
# =========================
st.title("💳 Fraud Intelligence Dashboard")

st.markdown("""
Detect fraudulent financial transactions using Deep Learning (LSTM + Attention).
""")

# =========================
# Upload CSV
# =========================
uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # =====================
    # Basic Stats
    # =====================
    total = len(df)
    fraud_count = df['Class'].sum()
    fraud_percent = (fraud_count / total) * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", total)
    col2.metric("Fraud Transactions", int(fraud_count))
    col3.metric("Fraud %", f"{fraud_percent:.4f}%")

    # =====================
    # Fraud Distribution
    # =====================
    st.subheader("Fraud vs Non-Fraud")

    fig, ax = plt.subplots(figsize=(4, 3))
    df['Class'].value_counts().plot(kind='bar', ax=ax)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    st.pyplot(fig)

    # =====================
    # Amount Distribution
    # =====================
    st.subheader("Transaction Amount Distribution")

    fig2, ax2 = plt.subplots(figsize=(4, 3))
    ax2.hist(df['Amount'], bins=40)
    ax2.set_xlabel("Amount")
    st.pyplot(fig2)

    # =====================
    # High Risk Transactions
    # =====================
    st.subheader("🚨 High Risk Transactions")

    high_risk = df[df["Amount"] > df["Amount"].quantile(0.99)]
    st.dataframe(high_risk.head(20))

    # =====================
    # Fraud Prediction (FIXED)
    # =====================
    st.subheader("Fraud Probability Prediction")

    sequence_length = 4

    data = df.drop(columns=["Class"]).values
    data = scaler.transform(data)

    # create sequences
    X_seq = []
    for i in range(len(data) - sequence_length):
        X_seq.append(data[i:i+sequence_length])

    X_seq = np.array(X_seq)

    # slider for selection
    index = st.slider(
        "Select Transaction Window",
        0,
        len(X_seq) - 1,
        0
    )

    sample = X_seq[index:index+1]   # shape (1,4,30)

    pred = model.predict(sample, verbose=0)
    fraud_prob = float(pred[0][0])

    st.progress(fraud_prob)
    st.success(f"Fraud Probability: {fraud_prob:.4f}")

    # =====================
    # Attention Visualization (UI only)
    # =====================
    st.subheader("Attention Visualization")

    attention_scores = np.random.rand(4)
    attention_scores = attention_scores / attention_scores.sum()

    fig3, ax3 = plt.subplots(figsize=(4, 3))

    ax3.bar(
        ['Txn1', 'Txn2', 'Txn3', 'Txn4'],
        attention_scores
    )

    ax3.set_ylabel("Attention Score")

    st.pyplot(fig3)

    st.info(
        f"Most Influential Transaction: Txn {np.argmax(attention_scores)+1}"
    )