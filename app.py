
import streamlit as st
import pandas as pd
import joblib
import gdown
import os

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

# Download and load the trained pipeline
@st.cache_resource
def load_model():
    file_path = "used_car_price_pipeline.pkl"

    if not os.path.exists(file_path):
        gdown.download(
            id="12KXgrNt5TZA_9uQ0QQD6XCH0R3GNVYKP",
            output=file_path,
            quiet=False
        )

    return joblib.load(file_path)

try:
    pipeline = load_model()
except Exception as e:
    st.error("Model loading failed. Check your Google Drive sharing settings.")
    st.stop()

# Application title
st.title("🚗 Used Car Price Prediction")
st.write("Enter your car details to estimate its resale price.")

st.header("Car Details")

# Categorical inputs
brand = st.selectbox("Car Brand", [
    'Ford', 'Honda', 'Hyundai', 'Kia', 'MG', 'Mahindra',
    'Maruti', 'Renault', 'Skoda', 'Tata', 'Toyota', 'Volkswagen'
])

car_model = st.selectbox("Car Model", [
    'Altroz', 'Amaze', 'Aspire', 'Astor', 'Baleno', 'Bolero',
    'Brezza', 'Carens', 'City', 'Comet', 'Creta', 'Duster',
    'Dzire', 'EcoSport', 'Endeavour', 'Ertiga', 'Etios', 'Figo',
    'Fortuner', 'Glanza', 'Grand i10', 'Harrier', 'Hector',
    'Innova', 'Jazz', 'Kiger', 'Kushaq', 'Kwid', 'Nexon',
    'Octavia', 'Polo', 'Punch', 'Rapid', 'Scorpio', 'Seltos',
    'Slavia', 'Sonet', 'Swift', 'Taigun', 'Thar', 'Tiago',
    'Tigor', 'Triber', 'Urban Cruiser', 'Vento', 'Venue',
    'Verna', 'Virtus', 'WR-V', 'Wagon R', 'XUV500',
    'XUV700', 'i10', 'i20'
])

fuel = st.selectbox("Fuel Type", [
    'CNG', 'DIESEL', 'Diesel', 'Electric', 'LPG',
    'Petrol', 'Petrol ', 'petrol'
])

transmission = st.selectbox("Transmission", [
    'AUTOMATIC', 'Automatic', 'Manual', 'Manual ', 'manual'
])

owner = st.selectbox("Owner Type", [
    'First Owner', 'First owner', 'Fourth & Above',
    'Second Owner', 'Third Owner', 'Third Owner ',
    'second owner'
])

seller = st.selectbox("Seller Type", [
    'Dealer', 'Individual', 'Trustmark Dealer'
])

city = st.selectbox("City", [
    'Ahmedabad', 'Bengaluru', 'Chennai', 'Coimbatore',
    'Delhi', 'Hyderabad', 'Jaipur', 'Kochi', 'Mumbai', 'Pune'
])

# Numerical inputs
year = st.number_input(
    "Manufacturing Year",
    min_value=1995,
    max_value=2026,
    value=2020
)

km = st.number_input(
    "Kilometers Driven",
    min_value=0,
    max_value=1200000,
    value=30000
)

mileage = st.number_input(
    "Mileage (KMPL)",
    min_value=7.0,
    max_value=35.0,
    value=18.5
)

engine = st.number_input(
    "Engine (CC)",
    min_value=800.0,
    max_value=2500.0,
    value=1500.0
)

power = st.number_input(
    "Max Power (BHP)",
    min_value=35.0,
    max_value=197.4,
    value=75.4
)

seats = st.number_input(
    "Number of Seats",
    min_value=4,
    max_value=8,
    value=5
)

# Prediction
if st.button("Predict Car Price"):

    car_age = 2026 - year

    input_data = pd.DataFrame([{
        "brand": brand,
        "model": car_model,
        "kilometers_driven": km,
        "fuel_type": fuel,
        "transmission": transmission,
        "owner_type": owner,
        "seller_type": seller,
        "city": city,
        "mileage_kmpl": mileage,
        "engine_cc": engine,
        "max_power_bhp": power,
        "seats": seats,
        "car_age": car_age
    }])

    try:
        prediction = pipeline.predict(input_data)[0]

        st.success(
            f"Estimated Resale Price: ₹{prediction:,.2f}"
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
