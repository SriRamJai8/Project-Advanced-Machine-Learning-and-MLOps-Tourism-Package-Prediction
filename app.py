# ============================================================
# Tourism Package Prediction - Streamlit Application
# ============================================================

import streamlit as st
import pandas as pd
import joblib

# ------------------------------------------------------------
# Load Trained Model
# ------------------------------------------------------------
model = joblib.load("models/best_model.pkl")

# ------------------------------------------------------------
# Page Title
# ------------------------------------------------------------
st.set_page_config(page_title="Tourism Package Prediction")

st.title("🌍 Tourism Package Prediction")
st.write(
    """
    This application predicts whether a customer is likely to purchase
    the Wellness Tourism Package based on customer information.
    """
)

st.markdown("---")

# ------------------------------------------------------------
# User Inputs
# ------------------------------------------------------------

age = st.number_input("Age", min_value=18, max_value=70, value=35)

typeofcontact = st.selectbox(
    "Type of Contact",
    [0, 1],
    format_func=lambda x: "Company Invited" if x == 0 else "Self Enquiry"
)

citytier = st.selectbox("City Tier", [1, 2, 3])

durationofpitch = st.number_input(
    "Duration of Pitch",
    min_value=5,
    max_value=120,
    value=15
)

occupation = st.selectbox(
    "Occupation",
    [0, 1, 2, 3],
    format_func=lambda x: {
        0: "Free Lancer",
        1: "Large Business",
        2: "Salaried",
        3: "Small Business"
    }[x]
)

gender = st.selectbox(
    "Gender",
    [0, 1],
    format_func=lambda x: "Female" if x == 0 else "Male"
)

numberofpersonvisiting = st.slider(
    "Number of Persons Visiting",
    1,
    5,
    2
)

numberoffollowups = st.slider(
    "Number of Follow Ups",
    1,
    6,
    3
)

productpitched = st.selectbox(
    "Product Pitched",
    [0, 1, 2, 3, 4],
    format_func=lambda x: {
        0: "Basic",
        1: "Deluxe",
        2: "King",
        3: "Standard",
        4: "Super Deluxe"
    }[x]
)

preferredpropertystar = st.selectbox(
    "Preferred Property Star",
    [3, 4, 5]
)

maritalstatus = st.selectbox(
    "Marital Status",
    [0, 1, 2, 3],
    format_func=lambda x: {
        0: "Divorced",
        1: "Married",
        2: "Single",
        3: "Unmarried"
    }[x]
)

numberoftrips = st.slider(
    "Number of Trips",
    1,
    22,
    3
)

passport = st.selectbox(
    "Passport",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Yes"
)

pitchsatisfactionscore = st.slider(
    "Pitch Satisfaction Score",
    1,
    5,
    3
)

owncar = st.selectbox(
    "Own Car",
    [0, 1],
    format_func=lambda x: "No" if x == 0 else "Yes"
)

numberofchildrenvisiting = st.slider(
    "Number of Children Visiting",
    0,
    3,
    1
)

designation = st.selectbox(
    "Designation",
    [0, 1, 2, 3, 4],
    format_func=lambda x: {
        0: "AVP",
        1: "Executive",
        2: "Manager",
        3: "Senior Manager",
        4: "VP"
    }[x]
)

monthlyincome = st.number_input(
    "Monthly Income",
    min_value=1000,
    max_value=100000,
    value=25000
)

# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------

if st.button("Predict"):

    input_df = pd.DataFrame([[
        age,
        typeofcontact,
        citytier,
        durationofpitch,
        occupation,
        gender,
        numberofpersonvisiting,
        numberoffollowups,
        productpitched,
        preferredpropertystar,
        maritalstatus,
        numberoftrips,
        passport,
        pitchsatisfactionscore,
        owncar,
        numberofchildrenvisiting,
        designation,
        monthlyincome
    ]], columns=[
        'Age',
        'TypeofContact',
        'CityTier',
        'DurationOfPitch',
        'Occupation',
        'Gender',
        'NumberOfPersonVisiting',
        'NumberOfFollowups',
        'ProductPitched',
        'PreferredPropertyStar',
        'MaritalStatus',
        'NumberOfTrips',
        'Passport',
        'PitchSatisfactionScore',
        'OwnCar',
        'NumberOfChildrenVisiting',
        'Designation',
        'MonthlyIncome'
    ])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.markdown("---")

    if prediction == 1:
        st.success("✅ Customer is likely to purchase the Wellness Tourism Package.")
    else:
        st.error("❌ Customer is unlikely to purchase the Wellness Tourism Package.")

    st.write(f"**Purchase Probability:** {probability:.2%}")