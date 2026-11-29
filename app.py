
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys

from database import get_db_records, insert_records


# -----------------------------
# RESOURCE PATH
# -----------------------------
def resource_path(filename):
    base_path = os.path.dirname(os.path.abspath(__file__))

    if getattr(sys, "frozen", False):
        base_path = sys._MEIPASS

    return os.path.join(base_path, filename)


# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="PV Cable Fault Detection",
    page_icon="🔎",
    layout="wide"
)


# -----------------------------
# LOAD TRAINED MODELS
# -----------------------------
@st.cache_resource
def load_models():

    lof_model = joblib.load(
        resource_path("lof_model.joblib")
    )

    lof_scaler = joblib.load(
        resource_path("lof_scaler.joblib")
    )

    svm_model = joblib.load(
        resource_path("svm_model.joblib")
    )

    return lof_model, lof_scaler, svm_model


try:
    lof_model, lof_scaler, svm_model = load_models()

except Exception as e:
    st.error(f"Could not load the models: {e}")
    st.stop()


# -----------------------------
# LOAD DATASET
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv(
        resource_path("sample_datacsv.csv")
    )


try:
    df = load_data()

except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.stop()


# -----------------------------
# FEATURE CONFIGURATION
# -----------------------------
FEATURES = [
    "I1", "I2", "V1", "V2",
    "Irr", "T1", "T2", "P1", "P2"
]


LOCATION_NAMES = {
    1: "S1 Cable only",
    2: "S2 Cable only",
    3: "Both Cable (S1 and S2)"
}


# -----------------------------
# HEADER
# -----------------------------
st.title(
    "Machine Learning-Based Cable Fault Detection in PV System using LocalOutlierFactor"
)

st.write(
    "This system uses Local Outlier Factor (LOF) "
    "to detect abnormal measurements and Support Vector "
    "Machine (SVM) to predict the fault location."
)

st.divider()


# -----------------------------
# SIDEBAR
# -----------------------------
page = st.sidebar.radio(
    "Navigation",
    [
        "Fault Prediction",
        "Model Performance",
        "About",
        "Database Records"
    ]
)


# -----------------------------
# FAULT PREDICTION PAGE
# -----------------------------
if page == "Fault Prediction":

    st.subheader("Enter PV Measurements")

    st.write(
        "Enter the electrical and environmental "
        "measurements in the units used during training."
    )

    with st.form("fault_prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            I1 = st.selectbox(
                "String 1 Current (I1)", df["I1"]
            )

            I2 = st.selectbox(
                "String 2 Current (I2)", df["I2"]
            )

            V1 = st.selectbox(
                "String 1 Voltage (V1)", df["V1"]
            )

        with col2:

            V2 = st.selectbox(
                "String 2 Voltage (V2)", df["V2"]
            )

            Irr = st.selectbox(
                "Irradiance (Irr)", df["Irr"]
            )

            T1 = st.selectbox(
                "String 1 Temperature (T1)", df["T1"]
            )

        with col3:

            T2 = st.selectbox(
                "String 2 Temperature (T2)", df["T2"]
            )

            P1 = st.selectbox(
                "String 1 Power (P1)", df["P1"]
            )

            P2 = st.selectbox(
                "String 2 Power (P2)", df["P2"]
            )

        submitted = st.form_submit_button(
            "Detect",
            type="primary",
            use_container_width=True
        )


    # -----------------------------
    # PREDICTION AND DATABASE INSERTION
    # -----------------------------
    if submitted:

        input_df = pd.DataFrame(
            [[I1, I2, V1, V2, Irr, T1, T2, P1, P2]],
            columns=FEATURES
        )

        try:

            # STEP 1: LOF FAULT DETECTION
            input_scaled = lof_scaler.transform(input_df)

            lof_result = int(
                lof_model.predict(input_scaled)[0]
            )

            # None means SVM was not executed
            svm_result = 0

            st.divider()
            st.subheader("Detection Result")

            if lof_result == 1:

                st.success(
                    "No anomaly detected by LocalOutlierFactor (LOF)."
                )

                st.info(
                    "The identification model was not run because "
                    "the detection model did not flag a fault."
                )

                st.dataframe(input_df)

            else:

                st.warning(
                    "Anomaly detected! Further identification is required."
                )

                # STEP 2: SVM FAULT IDENTIFICATION
                svm_result = int(
                    svm_model.predict(input_df)[0]
                )

                st.subheader("Fault Identification Result")

                if svm_result in LOCATION_NAMES:

                    st.error(
                        f"Predicted fault cable: "
                        f"{LOCATION_NAMES[svm_result]}"
                    )

                else:

                    st.warning(
                        f"Unknown location label returned: {svm_result}"
                    )

                st.dataframe(input_df)


            # -----------------------------
            # SAVE PREDICTION TO MYSQL
            # -----------------------------
            try:

                insert_records(
                    float(I1),
                    float(I2),
                    float(V1),
                    float(V2),
                    float(Irr),
                    float(T1),
                    float(T2),
                    float(P1),
                    float(P2),
                    lof_result,
                    svm_result
                )

                st.success(
                    "Prediction record saved successfully to the database."
                )

            except Exception as db_error:

                st.error(
                    f"Prediction completed, but database insertion failed: {db_error}"
                )


        except Exception as e:

            st.error(f"Prediction failed: {e}")

            st.caption(
                "Check that the feature names, feature order, "
                "units, and number of features match model training."
            )


# -----------------------------
# MODEL PERFORMANCE PAGE
# -----------------------------
elif page == "Model Performance":

    st.header("Model Evaluation Performance")

    st.caption(
        "These are the test results reported during model evaluation."
    )

    st.subheader("1. LOF — Fault Detection")

    a, b, c, d = st.columns(4)

    a.metric("Accuracy", "96.00%")
    b.metric("Fault Precision", "98.65%")
    c.metric("Fault Recall", "96.45%")
    d.metric("Fault F1-score", "97.54%")

    st.write("**LOF Confusion Matrix**")

    lof_cm = pd.DataFrame(
        [[3828, 541]],
        index=["Actual Normal"],
        columns=["Predicted Normal", "Predicted Fault"]
    )

    st.dataframe(
        lof_cm,
        use_container_width=True
    )

    st.caption(
        "Rows represent actual classes; columns represent predicted classes."
    )

    st.divider()

    st.subheader("2. SVM — Fault Identification")

    a, b, c, d = st.columns(4)

    a.metric("Accuracy", "98.17%")
    b.metric("Weighted Precision", "98.17%")
    c.metric("Weighted Recall", "98.17%")
    d.metric("Weighted F1-score", "98.17%")

    st.write("**SVM Confusion Matrix**")

    svm_cm = pd.DataFrame(
        [
            [5761, 0, 243],
            [0, 4952, 140],
            [233, 130, 29407]
        ],
        index=["Actual S1", "Actual S2", "Actual Both"],
        columns=["Predicted S1", "Predicted S2", "Predicted Both"]
    )

    st.dataframe(
        svm_cm,
        use_container_width=True
    )


# -----------------------------
# ABOUT PAGE
# -----------------------------
elif page == "About":

    st.header("About the System")

    st.write("""
    This application uses two machine learning models:

    **Local Outlier Factor (LOF):**

    Identifies observations that differ from the local
    patterns learned from normal PV measurements.

    **Support Vector Machine (SVM):**

    Predicts the location of a fault after LOF detects
    an anomaly.

    **Possible localization results:**

    - S1 only
    - S2 only
    - Both strings

    The system's output is a model prediction, not a
    substitute for physical inspection of the PV array.
    """)


# -----------------------------
# DATABASE RECORDS PAGE
# -----------------------------
elif page == "Database Records":

    st.header("Stored Prediction Records")

    try:

        db = get_db_records()

        if db.empty:

            st.info(
                "No prediction records have been saved yet."
            )

        else:

            st.success(
                f"Total prediction records: {len(db)}"
            )

            st.dataframe(
                db,
                use_container_width=True
            )

    except Exception as e:

        st.error(
            f"Could not retrieve database records: {e}"
        )
