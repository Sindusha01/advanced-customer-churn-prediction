
import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

from features import add_features

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_model():

    model = joblib.load(
        BASE_DIR / "models/best_churn_model.pkl"
    )

    with open(
        BASE_DIR / "models/model_metadata.json"
    ) as f:

        metadata = json.load(f)

    return model, metadata


model, metadata = load_model()

st.sidebar.title("Churn Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Customer Prediction",
        "Model Performance",
        "Explainable AI",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.write("CS 7050")
st.sidebar.write("Data Warehousing and Data Mining")


if page == "Customer Prediction":

    st.title("Customer Churn Prediction System")

    st.caption(
        "Advanced Ensemble Machine Learning"
    )

    st.info(
        f"Selected Model: {metadata['model_name']}"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("Customer Information")

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            ["No", "Yes"]
        )

        partner = st.selectbox(
            "Partner",
            ["No", "Yes"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["No", "Yes"]
        )

        tenure = st.slider(
            "Tenure (Months)",
            0, 72, 12
        )

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

    with col2:

        st.subheader("Service Information")

        phone = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        if phone == "Yes":

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes"]
            )

        else:

            multiple_lines = "No phone service"

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        service_options = (
            ["No internet service"]
            if internet == "No"
            else ["No", "Yes"]
        )

        security = st.selectbox(
            "Online Security",
            service_options
        )

        backup = st.selectbox(
            "Online Backup",
            service_options
        )

        protection = st.selectbox(
            "Device Protection",
            service_options
        )

        support = st.selectbox(
            "Technical Support",
            service_options
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            service_options
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            service_options
        )

    with col3:

        st.subheader("Billing Information")

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=75.0
        )

        total = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=15000.0,
            value=900.0
        )

    if st.button(
        "Predict Customer Churn",
        type="primary"
    ):

        customer = pd.DataFrame([{

            "gender": gender,

            "SeniorCitizen": int(
                senior == "Yes"
            ),

            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,

            "PhoneService": phone,
            "MultipleLines": multiple_lines,

            "InternetService": internet,

            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,

            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,

            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,

            "MonthlyCharges": monthly,
            "TotalCharges": total

        }])

        customer = add_features(customer)

        customer = customer[
            metadata["feature_columns"]
        ]

        probability = model.predict_proba(
            customer
        )[0, 1]

        threshold = metadata["threshold"]

        st.divider()

        st.subheader("Prediction Results")

        result1, result2, result3 = st.columns(3)

        result1.metric(
            "Estimated Churn Probability",
            f"{probability:.2%}"
        )

        result2.metric(
            "Decision Threshold",
            f"{threshold:.2f}"
        )

        result3.metric(
            "Predicted Class",
            "Churn"
            if probability >= threshold
            else "No Churn"
        )

        st.progress(float(probability))

        if probability >= threshold:

            st.error(
                "Prediction: Likely to Churn"
            )

            st.subheader(
                "Potential Retention Actions"
            )

            st.write(
                "- Review customer satisfaction."
            )

            st.write(
                "- Evaluate suitable contract offers."
            )

            st.write(
                "- Investigate technical support needs."
            )

            st.write(
                "- Review billing concerns."
            )

        else:

            st.success(
                "Prediction: Not Likely to Churn"
            )

        st.caption(
            "The probability is an uncalibrated "
            "model estimate, not a guaranteed outcome."
        )


elif page == "Model Performance":

    st.title("Machine Learning Performance Dashboard")

    results = pd.read_csv(
        BASE_DIR /
        "results/final_model_comparison.csv"
    )

    st.subheader("Seven-Model Comparison")

    st.dataframe(
        results.round(4),
        use_container_width=True
    )

    st.subheader("Model Performance Visualization")

    st.image(
        str(
            BASE_DIR /
            "results/final_model_comparison.png"
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("ROC Curves")

        st.image(
            str(
                BASE_DIR /
                "results/roc_curve_comparison.png"
            )
        )

    with col2:

        st.subheader("Precision-Recall Curves")

        st.image(
            str(
                BASE_DIR /
                "results/precision_recall_curves.png"
            )
        )

    st.subheader("Threshold Optimization")

    st.image(
        str(
            BASE_DIR /
            "results/threshold_optimization.png"
        )
    )

    st.subheader("Selected Model Confusion Matrix")

    st.image(
        str(
            BASE_DIR /
            "results/best_model_confusion_matrix.png"
        )
    )


elif page == "Explainable AI":

    st.title("Explainable Artificial Intelligence")

    st.write(
        "SHAP explains the optimized XGBoost model. "
        "Permutation importance explains the selected "
        "final model."
    )

    st.subheader("Global SHAP Feature Importance")

    st.image(
        str(
            BASE_DIR /
            "results/shap_feature_importance.png"
        )
    )

    st.subheader("SHAP Beeswarm Plot")

    st.image(
        str(
            BASE_DIR /
            "results/shap_beeswarm.png"
        )
    )

    st.subheader("Individual Prediction Explanation")

    st.image(
        str(
            BASE_DIR /
            "results/shap_waterfall.png"
        )
    )

    st.caption(
        "This waterfall plot explains a saved test "
        "example, not the currently entered customer."
    )

    st.subheader("Selected Model Feature Importance")

    st.image(
        str(
            BASE_DIR /
            "results/permutation_importance.png"
        )
    )


elif page == "About Project":

    st.title("About the Project")

    st.markdown(
        """
        ### Customer Churn Prediction Using Advanced
        Ensemble Machine Learning and Explainable AI

        **Course:** CS 7050 - Data Warehousing and Data Mining

        **Dataset:** IBM Telco Customer Churn

        ### Machine Learning Models

        - Logistic Regression
        - Decision Tree
        - Random Forest
        - XGBoost
        - LightGBM
        - CatBoost
        - Stacking Ensemble

        ### Advanced Techniques

        - Feature Engineering
        - Stratified Cross-Validation
        - SMOTENC
        - Class Weighting
        - Optuna Hyperparameter Optimization
        - Threshold Optimization
        - SHAP Explainable AI
        - Permutation Feature Importance

        ### Objective

        Predict telecommunications customer churn
        and investigate the customer characteristics
        associated with churn risk.
        """
    )

st.divider()

st.caption(
    "Customer Churn Intelligence | Academic Project"
)
