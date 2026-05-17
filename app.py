import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------
# LOAD MODELS & DATA
# ---------------------------
model = joblib.load("carbon_emission_dt_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("model_columns.pkl")

df = pd.read_csv("clean_agrofood_co2_emissions.xls")

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Carbon Emission AI Dashboard",
    layout="wide",
    page_icon="🌍"
)

# ---------------------------
# HEADER
# ---------------------------
st.markdown("""
    <h1 style='text-align: center; color: #2E8B57;'>
    🌍 Carbon Emission Prediction & Analytics Dashboard
    </h1>
""", unsafe_allow_html=True)

st.markdown("---")

# ---------------------------
# SIDEBAR NAVIGATION
# ---------------------------
st.sidebar.title("📊 Navigation")

page = st.sidebar.radio(
    "Go to",
    ["🏠 Overview", "🌍 Top Emitters", "📈 Trends", "🤖 Prediction System", "📊 Model Info"]
)

# ---------------------------
# OVERVIEW
# ---------------------------
if page == "🏠 Overview":
    st.subheader("Dataset Overview")

    st.dataframe(df.head())

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Countries", df["area"].nunique() if "area" in df.columns else "N/A")

# ---------------------------
# TOP EMITTERS
# ---------------------------
elif page == "🌍 Top Emitters":

    st.subheader(" Top 10 Emitting Countries")

    top = df.groupby("area")["total_emission"].mean().sort_values(ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10,5))

    colors = sns.color_palette("Reds_r", len(top))

    top.plot(kind="bar", color=colors, ax=ax)

    plt.xticks(rotation=45)
    plt.ylabel("Average Emission")

    st.pyplot(fig)

    st.info("Darker bars indicate higher emission levels.")

# ---------------------------
# TRENDS
# ---------------------------
elif page == "📈 Trends":

    st.subheader("📊 Emission Trend Over Time")

    trend = df.groupby("year")["total_emission"].mean()

    fig, ax = plt.subplots()

    ax.plot(trend.index, trend.values, color="darkblue", linewidth=3)

    ax.set_xlabel("Year")
    ax.set_ylabel("Emission")

    st.pyplot(fig)

# ---------------------------
# PREDICTION SYSTEM
# ---------------------------
elif page == "🤖 Prediction System":

    st.subheader("🔮 Predict Carbon Emission")

    st.markdown("Fill all feature values below:")

    input_data = {}

    cols = st.columns(2)

    for i, col in enumerate(columns):
        with cols[i % 2]:
            input_data[col] = st.number_input(col, value=0.0)

    if st.button(" Predict Now"):

        input_df = pd.DataFrame([input_data])
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]

        # ---------------- INTERPRETATION ----------------
        if prediction < 5:
            level = "🟢 Low Emission"
            msg = "Environment impact is minimal."
        elif prediction < 15:
            level = "🟠 Moderate Emission"
            msg = "Medium environmental impact."
        else:
            level = "🔴 High Emission"
            msg = "High environmental risk!"

        # ---------------- OUTPUT ----------------
        st.success(f"🌱 Predicted Carbon Emission: {prediction:.2f}")

        st.markdown(f"""
        ### Interpretation
        **Level:** {level}

        **Insight:** {msg}
        """)

# ---------------------------
# MODEL Performance
# ---------------------------
elif page == "📊 Model Info":

    st.subheader("📊 Model Performance")

    metrics_df = pd.DataFrame({
        "Metric": ["R² Score", "MAE", "RMSE"],
        "Value": ["0.9814", "0.0719", "0.2065"],
        "Description": [
            "Explains model accuracy",
            "Average prediction error",
            "Root mean squared error"
        ]
    })

    styled_table = metrics_df.style\
        .set_properties(**{
            'background-color': '#f9f9f9',
            'color': 'black',
            'border-color': 'gray',
            'text-align': 'center'
        })\
        .set_table_styles([
            {
                'selector': 'th',
                'props': [
                    ('background-color', '#2E8B57'),
                    ('color', 'white'),
                    ('font-size', '14px')
                ]
            },
            {
                'selector': 'tr:hover',
                'props': [
                    ('background-color', '#ffe6e6')
                ]
            }
        ])

    st.dataframe(
        metrics_df,
        use_container_width=True
    )

    st.info("Decision Tree Regressor achieved the best performance on unseen data.")