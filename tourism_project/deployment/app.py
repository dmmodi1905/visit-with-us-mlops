"""Streamlit application for Wellness Tourism purchase propensity."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.joblib"
METRICS_PATH = APP_DIR / "metrics.json"
st.set_page_config(page_title="Visit with Us | Wellness Predictor", page_icon="🌿", layout="centered")
st.title("🌿 Visit with Us")
st.subheader("Wellness Tourism Package – Purchase Propensity")
st.write("Estimate a customer's likelihood of purchasing the package to support targeted, human-reviewed marketing outreach.")

if not MODEL_PATH.is_file():
    st.error("Model file is missing. Run the GitHub Actions training workflow and ensure model.joblib is committed.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
with st.form("customer_profile"):
    st.markdown("### Customer profile")
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
        city_tier = st.selectbox("City tier", [1, 2, 3], index=1)
        occupation = st.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
        gender = st.selectbox("Gender", ["Female", "Male", "Fe Male"])
        marital = st.selectbox("Marital status", ["Single", "Divorced", "Married", "Unmarried"])
        income = st.number_input("Monthly income", min_value=0, value=25000, step=1000)
    with c2:
        visitors = st.number_input("Number of people visiting", min_value=1, max_value=10, value=2)
        children = st.number_input("Children below age 5", min_value=0, max_value=8, value=0)
        hotel = st.selectbox("Preferred property stars", [3.0, 4.0, 5.0], index=1)
        trips = st.number_input("Number of trips per year", min_value=0.0, max_value=30.0, value=3.0, step=0.5)
        passport = st.selectbox("Has passport", [0, 1], format_func=lambda v: "Yes" if v else "No")
        own_car = st.selectbox("Owns a car", [0, 1], format_func=lambda v: "Yes" if v else "No")
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    st.markdown("### Sales interaction")
    c3, c4 = st.columns(2)
    with c3:
        pitch_score = st.slider("Pitch satisfaction score", 1, 5, 3)
        product = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    with c4:
        followups = st.number_input("Number of follow-ups", min_value=0, max_value=20, value=3)
        pitch_duration = st.number_input("Pitch duration (minutes)", min_value=0.0, max_value=120.0, value=15.0, step=1.0)
    submitted = st.form_submit_button("Predict purchase likelihood", type="primary")

if submitted:
    customer = pd.DataFrame([{
        "Age": age, "TypeofContact": contact, "CityTier": city_tier,
        "DurationOfPitch": pitch_duration, "Occupation": occupation, "Gender": gender,
        "NumberOfPersonVisiting": visitors, "NumberOfFollowups": followups,
        "ProductPitched": product, "PreferredPropertyStar": hotel,
        "MaritalStatus": marital, "NumberOfTrips": trips, "Passport": passport,
        "PitchSatisfactionScore": pitch_score, "OwnCar": own_car,
        "NumberOfChildrenVisiting": children, "Designation": designation,
        "MonthlyIncome": income,
    }])
    probability = float(model.predict_proba(customer)[0, 1])
    st.metric("Estimated purchase probability", f"{probability:.1%}")
    if probability >= 0.5:
        st.success("Higher propensity: consider a personalized wellness-package follow-up.")
    else:
        st.info("Lower propensity: consider a nurture campaign or collect more preferences before outreach.")
    st.caption("This is a statistical estimate, not a guarantee or an automatic eligibility decision.")

if METRICS_PATH.is_file():
    with st.expander("Model evaluation details"):
        metadata = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.write("Model:", metadata.get("model_name", "Not available"))
        st.json(metadata.get("metrics", {}))
