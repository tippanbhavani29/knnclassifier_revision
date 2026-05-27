import streamlit as st
import pandas as pd
import numpy as np
import pickle

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Customer Satisfaction Prediction",
    page_icon="🛒",
    layout="wide"
)

# =========================================
# LOAD SAVED FILES
# =========================================

model = pickle.load(
    open('models/knn_classifier.pkl', 'rb')
)

scaler = pickle.load(
    open('models/scaler.pkl', 'rb')
)

columns = pickle.load(
    open('models/columns.pkl', 'rb')
)

label_encoder = pickle.load(
    open('models/label_encoder.pkl', 'rb')
)

# =========================================
# TITLE
# =========================================

st.title("🛒 Customer Satisfaction Prediction")

st.markdown("""
Predict customer satisfaction level using KNN Classifier.
""")

st.write("---")

 
# =========================================
# USER INPUTS
# =========================================

st.header("📝 Enter Customer Details")

col1, col2 = st.columns(2)

# =========================================
# COLUMN 1
# =========================================

with col1:

    age = st.slider(
        "Age",
        18,
        80,
        30
    )

    total_spend = st.number_input(
        "Total Spend",
        min_value=0.0,
        max_value=100000.0,
        value=5000.0
    )

    items_purchased = st.number_input(
        "Items Purchased",
        min_value=1,
        max_value=100,
        value=10
    )

    average_rating = st.slider(
        "Average Rating",
        1.0,
        5.0,
        4.0
    )

# =========================================
# COLUMN 2
# =========================================

with col2:

    days_since_last_purchase = st.number_input(
        "Days Since Last Purchase",
        min_value=0,
        max_value=365,
        value=30
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    city = st.selectbox(
        "City",
        [
            "New York",
            "Los Angeles",
            "Chicago",
            "San Francisco",
            "Miami"
        ]
    )

    membership_type = st.selectbox(
        "Membership Type",
        ["Bronze", "Silver", "Gold"]
    )

    discount_applied = st.selectbox(
        "Discount Applied",
        [True, False]
    )

# =========================================
# FEATURE ENGINEERING
# =========================================

customer_value_score = (
    total_spend *
    average_rating
)

frequent_buyer = 1 if items_purchased > 15 else 0

recent_customer = (
    1 if days_since_last_purchase < 30 else 0
)

# =========================================
# CREATE INPUT DATAFRAME
# =========================================

input_data = {
    'Age': age,
    'Total Spend': total_spend,
    'Items Purchased': items_purchased,
    'Average Rating': average_rating,
    'Days Since Last Purchase': days_since_last_purchase,
    'Discount Applied': int(discount_applied),
    'Customer_Value_Score': customer_value_score,
    'Frequent_Buyer': frequent_buyer,
    'Recent_Customer': recent_customer
}

input_df = pd.DataFrame([input_data])

# =========================================
# HANDLE DUMMY VARIABLES
# =========================================

gender_col = f"Gender_{gender}"

if gender_col in columns:
    input_df[gender_col] = 1

city_col = f"City_{city}"

if city_col in columns:
    input_df[city_col] = 1

membership_col = f"Membership Type_{membership_type}"

if membership_col in columns:
    input_df[membership_col] = 1

# =========================================
# ADD MISSING COLUMNS
# =========================================

for col in columns:

    if col not in input_df.columns:
        input_df[col] = 0

# =========================================
# COLUMN ORDER
# =========================================

input_df = input_df[columns]

# =========================================
# SCALING
# =========================================

input_scaled = scaler.transform(input_df)

# =========================================
# PREDICTION
# =========================================

if st.button("🚀 Predict Satisfaction"):

    prediction = model.predict(input_scaled)

    prediction_label = label_encoder.inverse_transform(
        prediction
    )[0]

    st.success(
        f"Predicted Satisfaction Level: {prediction_label}"
    )

    st.balloons()

# =========================================
# SHOW INPUT DATA
# =========================================

with st.expander("📂 View Input Data"):

    st.dataframe(input_df)

# =========================================
# FOOTER
# =========================================

st.write("---")

st.markdown("""
### 👩‍💻 Project Details

- Model: KNN Classifier
- Problem Type: Multi-Class Classification
- Deployment: Streamlit
- Focus: Customer Satisfaction Analytics
""")