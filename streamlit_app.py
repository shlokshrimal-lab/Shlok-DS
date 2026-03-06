
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Page Config
st.set_page_config(page_title="Student Performance AI", layout="wide", page_icon="🎓")

# --- STEP 1: GENERATE DUMMY DATA ---
@st.cache_data
def load_data():
    # Creating a synthetic dataset for demonstration
    np.random.seed(42)
    n = 500
    hours_studied = np.random.randint(1, 10, n)
    attendance = np.random.randint(60, 100, n)
    sleep_hours = np.random.randint(4, 10, n)
    # Target score depends on features + some noise
    performance_score = (hours_studied * 5) + (attendance * 0.4) + (sleep_hours * 2) + np.random.normal(0, 5, n)

    df = pd.DataFrame({
        'Hours_Studied': hours_studied,
        'Attendance': attendance,
        'Sleep_Hours': sleep_hours,
        'Performance_Score': np.clip(performance_score, 0, 100)
    })
    return df

df = load_data()

# --- STEP 2: TRAIN THE MODEL ---
X = df[['Hours_Studied', 'Attendance', 'Sleep_Hours']]
y = df['Performance_Score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# --- STEP 3: STREAMLIT UI ---
st.title("🎓 Student Performance Prediction & Analysis")
st.markdown("Predict student outcomes and visualize key success factors instantly.")

# Sidebar for Navigation
menu = st.sidebar.radio("Navigation", ["Dashboard & Analysis", "Predict Performance"])

if menu == "Dashboard & Analysis":
    st.header("📊 Data Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Study Hours vs Score")
        fig1 = px.scatter(df, x="Hours_Studied", y="Performance_Score", color="Attendance",
                         title="Correlation: Study Hours vs Score", trendline="ols")
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.subheader("Attendance Impact")
        fig2 = px.histogram(df, x="Attendance", y="Performance_Score", histfunc="avg",
                           title="Average Score by Attendance %", color_discrete_sequence=['indianred'])
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

elif menu == "Predict Performance":
    st.header("🔮 Prediction Model")
    st.write("Enter student details below to estimate the final performance score.")

    col_a, col_b = st.columns(2)

    with col_a:
        h_studied = st.slider("Daily Study Hours", 0, 12, 5)
        attend = st.slider("Attendance Percentage", 0, 100, 85)
        sleep = st.slider("Sleep Hours", 4, 12, 7)

    with col_b:
        if st.button("Predict Score", type="primary"):
            # Model prediction
            input_data = np.array([[h_studied, attend, sleep]])
            prediction = model.predict(input_data)[0]

            st.metric(label="Predicted Performance Score", value=f"{prediction:.2f}/100")

            if prediction >= 75:
                st.success("High Performance Expected! 🌟")
            elif prediction >= 50:
                st.warning("Average Performance. Room for improvement. 📈")
            else:
                st.error("Low Performance Risk. Needs immediate attention! ⚠️")

    # Metrics section
    st.divider()
    st.subheader("Model Accuracy (Back-end Stats)")
    y_pred = model.predict(X_test)
    st.text(f"R² Score: {r2_score(y_test, y_pred):.2f}")
    st.text(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.2f}")
