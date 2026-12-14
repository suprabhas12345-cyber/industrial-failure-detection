
import streamlit as st

from src.prediction import predict_failure

st.set_page_config(
    page_title="Industrial Failure Detection",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 Industrial Failure Detection")
st.write(
    "Machine learning based predictive maintenance prototype"
)

st.info(
    "Enter machine operating measurements to estimate "
    "whether the machine may experience a failure."
)

st.divider()

st.subheader("Machine Parameters")

col1, col2 = st.columns(2)

with col1:
    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=250.0,
        max_value=350.0,
        value=300.0,
        step=0.1
    )

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=250.0,
        max_value=400.0,
        value=310.0,
        step=0.1
    )

with col2:
    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=500,
        max_value=5000,
        value=1500
    )

    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=100.0,
        value=40.0,
        step=0.1
    )

    tool_wear = st.number_input(
        "Tool Wear (minutes)",
        min_value=0,
        max_value=300,
        value=100
    )

st.divider()

if st.button("Analyze Machine", type="primary"):

    machine_data = {
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }

    try:
        result = predict_failure(machine_data)

        st.subheader("Prediction Results")

        probability = result["failure_probability"]

        st.metric(
            "Estimated model failure score",
            f"{probability * 100:.2f}%"
        )

        st.progress(probability)

        if result["prediction"] == 1:
            st.error(
                "⚠️ Potential Failure Detected"
            )
            st.warning(
                "This is a model-generated warning. "
                "It does not confirm that a failure will occur."
            )
        else:
            st.success(
                "No Failure Detected by the Model"
            )

        st.caption(
            f"Decision threshold: {result['threshold']:.2f}"
        )

        st.caption(
            f"Model: {result['model_name']}"
        )

    except FileNotFoundError as error:
        st.error(str(error))

    except Exception as error:
        st.error(f"Prediction error: {error}")

st.divider()

st.caption(
    "Educational prototype using the AI4I 2020 synthetic dataset. "
    "Not intended for real-world safety or maintenance decisions."
)
