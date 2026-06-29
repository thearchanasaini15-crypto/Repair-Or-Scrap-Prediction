import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image
from vehicle_detector import is_vehicle

# Load CNN model
model = tf.keras.models.load_model("car_damage_model.h5")

st.set_page_config(page_title="Repair-or-Scrap Prediction System")

st.title("🚗 Repair-or-Scrap Prediction System")
st.write("Upload a vehicle image to assess damage condition.")

vehicle_price = st.number_input(
    "Enter Vehicle Market Value (₹)",
    min_value=50000,
    max_value=5000000,
    value=500000
)

vehicle_age = st.number_input(
    "Vehicle Age (Years)",
    min_value=0,
    max_value=30,
    value=5
)

uploaded_file = st.file_uploader(
    "Upload Vehicle Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Open image
    img = Image.open(uploaded_file)

    # Save uploaded image temporarily
    img.save("temp.jpg")

    st.image(img, caption="Uploaded Image", use_container_width=True)

    # ---------------------------
    # YOLO Vehicle Detection
    # ---------------------------

    if not is_vehicle("temp.jpg"):
        st.error("❌ Invalid Image")
        st.warning("Please upload an image containing a car, truck, bus, or motorcycle.")
        st.stop()

    # ---------------------------
    # CNN Prediction
    # ---------------------------

    img = img.resize((224, 224))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    confidence = float(prediction[0][0])

    # ---------------------------
    # Damage Recommendation
    # ---------------------------

    if confidence > 0.5:
        st.success("✅ Vehicle appears to be in good condition")
        st.write(f"Confidence: {confidence*100:.2f}%")
        recommendation = "No major repair required"

    else:
        st.error("🚨 Vehicle Damage Detected")
        st.write(f"Confidence: {(1-confidence)*100:.2f}%")

        damage_score = (1-confidence) * 100

        if damage_score < 40:
            recommendation = "Minor Repair Recommended"

        elif damage_score < 70:
            recommendation = "Major Repair Recommended"

        else:
            recommendation = "Scrap Vehicle Recommended"

    st.subheader("Recommendation")
    st.info(recommendation)

    # ---------------------------
    # Salvage Value
    # ---------------------------

    if recommendation == "No major repair required":
        salvage_percent = 0.85

    elif recommendation == "Minor Repair Recommended":
        salvage_percent = 0.65

    elif recommendation == "Major Repair Recommended":
        salvage_percent = 0.45

    else:
        salvage_percent = 0.20

    age_factor = max(0.5, 1 - (vehicle_age * 0.03))

    salvage_value = vehicle_price * salvage_percent * age_factor

    st.subheader("💰 Estimated Salvage Value")
    st.success(f"₹ {salvage_value:,.0f}")

    # ---------------------------
    # Next Action
    # ---------------------------

    st.subheader("📋 Recommended Next Action")

    if recommendation == "No major repair required":
        st.success("✅ Vehicle is in good condition.")
        st.write("• Continue using the vehicle.")
        st.write("• Regular maintenance is recommended.")

    elif recommendation == "Minor Repair Recommended":
        st.warning("🔧 Minor Repair Required")
        st.write("• Visit the nearest authorized service center.")
        st.write("• Replace or repair damaged parts.")
        st.write("• Safe to drive after inspection.")

    elif recommendation == "Major Repair Recommended":
        st.warning("⚠ Major Repair Required")
        st.write("• Contact your insurance company.")
        st.write("• Get a professional inspection.")
        st.write("• Compare repair cost before proceeding.")

    else:
        st.error("🚨 Scrap Vehicle Recommended")
        st.write("• Contact your insurance provider.")
        st.write("• Request Total Loss Assessment.")
        st.write("• Sell the vehicle to an authorized salvage dealer.")