import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


# PAGE CONFIG

st.set_page_config(page_title="Mine vs Rock Detector", page_icon="💣", layout="wide")

# ADVANCED CSS (GLASS UI )

st.markdown("""
<style>

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

/* Title */
h1 {
    text-align: center;
    color: #00ffe0;
    font-size: 42px;
}

/* Card */
.card {
    background: rgba(255,255,255,0.05);
    padding: 25px;
    border-radius: 20px;
    backdrop-filter: blur(10px);
    box-shadow: 0 0 25px rgba(0,255,255,0.2);
}

/* Buttons */
button {
    border-radius: 12px !important;
    background: linear-gradient(45deg,#ff416c,#ff4b2b) !important;
    color: white !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.05);
    padding: 15px;
    border-radius: 15px;
}

</style>
""", unsafe_allow_html=True)


# HEADER

st.markdown("""
<h1>💣 Mine vs Rock Prediction System</h1>
<p style='text-align:center;color:lightgray'>
AI-powered sonar signal classification
</p>
""", unsafe_allow_html=True)


# LOAD DATA

try:
    data = pd.read_csv("sonar.csv", header=None)
except:
    st.error("❌ sonar.csv file not found")
    st.stop()


# PREPROCESS

X = data.drop(columns=60)
Y = data[60].map({"R": 0, "M": 1}).astype(int)


# SPLIT

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=42)


# SCALING

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# MODEL

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42
)
model.fit(X_train, Y_train)


# DASHBOARD

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Model Performance")

    st.metric("Train Accuracy", f"{model.score(X_train, Y_train)*100:.2f}%")
    st.metric("Test Accuracy", f"{model.score(X_test, Y_test)*100:.2f}%")

    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    fig, ax = plt.subplots()

    data[60].value_counts().plot(
        kind='bar',
        ax=ax,
        color=["#00ffcc", "#ff4b4b"]
    )

    ax.set_title("Rock vs Mine Distribution")
    st.pyplot(fig)

    st.markdown('</div>', unsafe_allow_html=True)


# FEATURE IMPORTANCE 
st.subheader("📊 Feature Importance")

importances = model.feature_importances_
fig, ax = plt.subplots(figsize=(6,3))
ax.plot(importances, color="#00ffe0")
ax.set_title("Feature Importance Graph")
st.pyplot(fig)

# SAMPLE INPUT
rock_sample = X[Y == 0].iloc[0]
mine_sample = X[Y == 1].iloc[0]

st.write("## 🎯 Input")

col1, col2 = st.columns(2)

with col1:
    if st.button("🪨 Rock Sample"):
        st.session_state["input"] = ",".join(map(str, rock_sample))

with col2:
    if st.button("💣 Mine Sample"):
        st.session_state["input"] = ",".join(map(str, mine_sample))

# INPUT BOX
input_data = st.text_area(
    "Enter 60 values:",
    value=st.session_state.get("input", ""),
    height=120
)

# PREDICTION
if st.button("🚀 Predict"):
    try:
        values = [float(i) for i in input_data.split(",")]

        if len(values) != 60:
            st.warning("⚠️ Enter exactly 60 values")
        else:
            arr = scaler.transform([values])

            pred = model.predict(arr)[0]
            prob = model.predict_proba(arr)[0]
            confidence = prob[pred] * 100

            st.write("## 🔍 Result")

            if pred == 0:
                st.markdown(f"""
                <div class="card" style="border:2px solid #00ffcc;">
                    <h2 style="color:#00ffcc;text-align:center;">
                    🪨 ROCK DETECTED</h2>
                    <p style="text-align:center;">
                    SAFE ZONE<br>Confidence: {confidence:.2f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown(f"""
                <div class="card" style="border:2px solid #ff4b4b;">
                    <h2 style="color:#ff4b4b;text-align:center;">
                    💣 MINE DETECTED</h2>
                    <p style="text-align:center;">
                    ⚠️ DANGER<br>Confidence: {confidence:.2f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)

            st.progress(int(confidence))

    except:
        st.error("❌ Invalid input")