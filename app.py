
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="California House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 California Housing Price Prediction")
st.write(
    "Predict district-level median house values "
    "using Multiple Linear Regression."
)

# --------------------------------
# FEATURES AND TARGET
# --------------------------------

features = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income"
]

target = "median_house_value"

# --------------------------------
# DATASET UPLOAD
# --------------------------------

st.sidebar.header("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload housing.csv",
    type=["csv"]
)

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    return df

if uploaded_file is not None:
    df = load_data(uploaded_file)

else:
    try:
        df = pd.read_csv("housing.csv")
    except FileNotFoundError:
        st.warning("Please upload housing.csv to continue.")
        st.stop()

# --------------------------------
# DATA CLEANING
# --------------------------------

df = df.drop_duplicates()

data = df[features + [target]].copy()

data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=[target])

X = data[features]
y = data[target]

# --------------------------------
# TRAIN TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# --------------------------------
# MODEL TRAINING
# --------------------------------

model = make_pipeline(
    SimpleImputer(strategy="median"),
    LinearRegression()
)

model.fit(X_train, y_train)

# --------------------------------
# MODEL EVALUATION
# --------------------------------

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

# --------------------------------
# DASHBOARD
# --------------------------------

st.subheader("📊 Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", f"{len(data):,}")
col2.metric("Training Records", f"{len(X_train):,}")
col3.metric("Testing Records", f"{len(X_test):,}")

st.subheader("📈 Model Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("MAE", f"${mae:,.2f}")
c2.metric("MSE", f"{mse:,.2f}")
c3.metric("RMSE", f"${rmse:,.2f}")
c4.metric("R² Score", f"{r2:.4f}")

# --------------------------------
# USER INPUT
# --------------------------------

st.divider()

st.subheader("🏡 Enter Housing Details")

col1, col2 = st.columns(2)

with col1:

    longitude = st.number_input(
        "Longitude",
        value=-119.5,
        min_value=-180.0,
        max_value=180.0
    )

    latitude = st.number_input(
        "Latitude",
        value=35.5,
        min_value=-90.0,
        max_value=90.0
    )

    housing_age = st.number_input(
        "Housing Median Age",
        min_value=1.0,
        value=25.0
    )

    total_rooms = st.number_input(
        "Total Rooms",
        min_value=1.0,
        value=2000.0
    )

with col2:

    total_bedrooms = st.number_input(
        "Total Bedrooms",
        min_value=0.0,
        value=400.0
    )

    population = st.number_input(
        "Population",
        min_value=1.0,
        value=1000.0
    )

    households = st.number_input(
        "Households",
        min_value=1.0,
        value=350.0
    )

    median_income = st.number_input(
        "Median Income (in $10,000 units)",
        min_value=0.0,
        value=4.0
    )

# --------------------------------
# PREDICTION
# --------------------------------

if st.button("Predict House Value", type="primary"):

    input_data = pd.DataFrame(
        [[
            longitude,
            latitude,
            housing_age,
            total_rooms,
            total_bedrooms,
            population,
            households,
            median_income
        ]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed!")

    st.metric(
        "Predicted Median House Value",
        f"${prediction:,.2f}"
    )

    st.info(
        "This is an estimated census-block-group "
        "median value, not a guaranteed individual "
        "property selling price."
    )

# --------------------------------
# ACTUAL VS PREDICTED
# --------------------------------

st.divider()

st.subheader("Actual vs Predicted Values")

comparison = pd.DataFrame({
    "Actual Value": y_test.values[:50],
    "Predicted Value": predictions[:50]
})

st.line_chart(comparison)

st.caption(
    "Model: Multiple Linear Regression | "
    "Dataset: California Housing Prices"
)
