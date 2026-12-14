import streamlit as st
from src.prediction import predict_failure

st.set_page_config(page_title="Industrial Failure Detection", page_icon="🏭")
st.title("🏭 Industrial Failure Detection")
st.write("A machine-learning prototype for identifying potential machine failures.")

st.subheader("Machine parameters")
machine_type = st.selectbox("Machine type", ["L", "M", "H"])
air_temperature = st.number_input("Air temperature (K)", 250.0, 350.0, 300.0)
process_temperature = st.number_input("Process temperature (K)", 250.0, 400.0, 310.0)
rotational_speed = st.number_input("Rotational speed (rpm)", 0, 5000, 1500)
torque = st.number_input("Torque (Nm)", 0.0, 200.0, 40.0)
tool_wear = st.number_input("Tool wear (minutes)", 0, 300, 100)

if st.button("Analyze machine"):
    machine_data = {
        "Type": machine_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
    }
    try:
        result = predict_failure(machine_data)
        st.subheader("Prediction")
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
    "Educational prototype only. Not a certified industrial safety or maintenance system."
)
