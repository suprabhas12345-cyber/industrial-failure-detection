import streamlit as st

from src.prediction import predict_failure


st.set_page_config(
    page_title="Industrial Failure Detection",
    page_icon="🏭"
)

st.title("🏭 Industrial Failure Detection")
st.write("Predict potential machine failures using machine sensor data.")

st.subheader("Enter Machine Parameters")

machine_type = st.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

air_temperature = st.number_input(
    "Air Temperature (K)",
    min_value=250.0,
    max_value=350.0,
    value=300.0
)

process_temperature = st.number_input(
    "Process Temperature (K)",
    min_value=250.0,
    max_value=400.0,
    value=310.0
)

rotational_speed = st.number_input(
    "Rotational Speed (rpm)",
    min_value=0,
    max_value=5000,
    value=1500
)

torque = st.number_input(
    "Torque (Nm)",
    min_value=0.0,
    max_value=200.0,
    value=40.0
)

tool_wear = st.number_input(
    "Tool Wear (minutes)",
    min_value=0,
    max_value=300,
    value=100
)


if st.button("Analyze Machine"):

    machine_data = {
        "Type": machine_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }

    try:
        result = predict_failure(machine_data)

        st.subheader("Prediction Result")

        if result["prediction"] == 1:
            st.error(result["status"])
        else:
            st.success(result["status"])

        st.metric(
            "Model-estimated failure probability",
            f"{result['failure_probability'] * 100:.2f}%"
        )

    except FileNotFoundError as error:
        st.warning(str(error))


st.caption(
    "Educational prototype only. Predictions are not a substitute "
    "for professional industrial safety or maintenance decisions."
)
