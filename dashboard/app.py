"""
Financial Fraud Detection Dashboard
-----------------------------------

End-to-end Streamlit prototype for:

Data
  -> Feature Engineering
  -> Model Training
  -> Model Evaluation
  -> Explainability
  -> Risk Scoring
  -> Decision Support
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models"
RESULTS_PATH = PROJECT_ROOT / "results"

TABLES_PATH = RESULTS_PATH / "tables"
FIGURES_PATH = RESULTS_PATH / "figures"

FEATURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "paysim_model_features_final.parquet"
)


# ============================================================
# 3. REQUIRED FILES
# ============================================================

REQUIRED_FILES = [
    MODEL_PATH / "xgboost.joblib",
    MODEL_PATH / "random_forest.joblib",
    MODEL_PATH / "logistic_regression.joblib",
    MODEL_PATH / "scaler.joblib",
    MODEL_PATH / "feature_columns.json",
    MODEL_PATH / "risk_scoring_config.json",

    TABLES_PATH / "model_validation_results.csv",
    TABLES_PATH / "final_test_results.csv",
    TABLES_PATH / "risk_distribution.csv",
    TABLES_PATH / "shap_feature_importance.csv",
]


def check_required_files() -> list[str]:
    """Return missing required files."""
    return [
        str(path)
        for path in REQUIRED_FILES
        if not path.exists()
    ]


# ============================================================
# 4. PROFESSIONAL CSS
# ============================================================

st.markdown(
    """
    <style>

    /* Main page */

    .main-title {
        font-size: 2.5rem;
        font-weight: 750;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        font-size: 1.05rem;
        color: #6b7280;
        margin-bottom: 1.2rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 0.6rem;
    }

    /* Login */

    .login-card {
        max-width: 500px;
        margin: 5rem auto 2rem auto;
        padding: 2.5rem;
        border-radius: 20px;
        background: white;
        border: 1px solid #e5e7eb;
        box-shadow: 0 15px 45px rgba(0, 0, 0, 0.08);
    }

    .login-logo {
        text-align: center;
        font-size: 4rem;
        margin-bottom: 0.5rem;
    }

    .login-title {
        text-align: center;
        font-size: 2rem;
        font-weight: 750;
        margin-bottom: 0.2rem;
    }

    .login-subtitle {
        text-align: center;
        color: #6b7280;
        margin-bottom: 1.8rem;
    }

    .login-footer {
        text-align: center;
        color: #9ca3af;
        font-size: 0.8rem;
        margin-top: 1.5rem;
    }

    /* Risk cards */

    .risk-high {
        padding: 1.2rem;
        border-radius: 14px;
        background: #fff1f2;
        border-left: 6px solid #dc2626;
    }

    .risk-medium {
        padding: 1.2rem;
        border-radius: 14px;
        background: #fff7ed;
        border-left: 6px solid #ea580c;
    }

    .risk-low {
        padding: 1.2rem;
        border-radius: 14px;
        background: #f0fdf4;
        border-left: 6px solid #16a34a;
    }

    /* Status */

    .status-online {
        display: inline-block;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
        background: #dcfce7;
        color: #166534;
        font-weight: 600;
        font-size: 0.85rem;
    }

    /* Footer */

    .app-footer {
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #e5e7eb;
        text-align: center;
        color: #9ca3af;
        font-size: 0.8rem;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 5. DEMO AUTHENTICATION
# ============================================================

# Prototype credentials.
# For production, use institutional authentication
# and secure credential storage.

DEMO_USERNAME = os.getenv(
    "FRAUD_APP_USERNAME",
    "admin"
)

DEMO_PASSWORD = os.getenv(
    "FRAUD_APP_PASSWORD",
    "Fraud@123"
)


def verify_credentials(
    username: str,
    password: str
) -> bool:
    """
    Verify prototype credentials using SHA-256.
    """
    entered_hash = hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()

    stored_hash = hashlib.sha256(
        DEMO_PASSWORD.encode("utf-8")
    ).hexdigest()

    return (
        username == DEMO_USERNAME
        and entered_hash == stored_hash
    )


def show_login_page() -> None:
    """Display professional login page."""

    st.markdown(
        '<div class="login-card">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="login-logo">🛡️</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="login-title">'
        'Financial Fraud Detection'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="login-subtitle">'
        'Intelligent Financial Transaction Monitoring'
        '</div>',
        unsafe_allow_html=True
    )

    username = st.text_input(
        "Username",
        placeholder="Enter username"
    )

    password = st.text_input(
        "Password",
        type="password",
        placeholder="Enter password"
    )

    login_clicked = st.button(
        "🔐 Sign In",
        type="primary",
        use_container_width=True
    )

    if login_clicked:

        if verify_credentials(
            username,
            password
        ):

            st.session_state.authenticated = True
            st.session_state.username = username

            st.rerun()

        else:

            st.error(
                "Invalid username or password."
            )

    st.markdown(
        '<div class="login-footer">'
        'Research Prototype • MSc Data Science'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )


# ============================================================
# 6. AUTHENTICATION STATE
# ============================================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "username" not in st.session_state:
    st.session_state.username = None


if not st.session_state.authenticated:

    show_login_page()

    st.stop()


# ============================================================
# 7. LOAD MODELS
# ============================================================

@st.cache_resource
def load_models():
    """Load trained models and scaler."""

    xgb_model = joblib.load(
        MODEL_PATH / "xgboost.joblib"
    )

    rf_model = joblib.load(
        MODEL_PATH / "random_forest.joblib"
    )

    logistic_model = joblib.load(
        MODEL_PATH / "logistic_regression.joblib"
    )

    scaler = joblib.load(
        MODEL_PATH / "scaler.joblib"
    )

    return (
        xgb_model,
        rf_model,
        logistic_model,
        scaler
    )


# ============================================================
# 8. LOAD RISK CONFIGURATION
# ============================================================

@st.cache_data
def load_config():
    """
    Load risk configuration.

    Handles both:
    {
        ...
    }

    and:

    [
        {
            ...
        }
    ]
    """

    with open(
        MODEL_PATH / "risk_scoring_config.json",
        "r",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    if isinstance(config, list):

        if not config:
            raise ValueError(
                "Risk configuration list is empty."
            )

        config = config[0]

    if not isinstance(config, dict):

        raise ValueError(
            "Risk configuration must be a JSON object."
        )

    return config


# ============================================================
# 9. LOAD FEATURE SCHEMA
# ============================================================

@st.cache_data
def load_feature_columns():
    """Load exact model training feature order."""

    with open(
        MODEL_PATH / "feature_columns.json",
        "r",
        encoding="utf-8"
    ) as f:

        columns = json.load(f)

    if not isinstance(columns, list):
        raise ValueError(
            "feature_columns.json must contain a list."
        )

    return columns


# ============================================================
# 10. LOAD PROJECT RESULTS
# ============================================================

@st.cache_data
def load_results():

    validation_results = pd.read_csv(
        TABLES_PATH
        / "model_validation_results.csv"
    )

    test_results = pd.read_csv(
        TABLES_PATH
        / "final_test_results.csv"
    )

    risk_distribution = pd.read_csv(
        TABLES_PATH
        / "risk_distribution.csv"
    )

    shap_importance = pd.read_csv(
        TABLES_PATH
        / "shap_feature_importance.csv"
    )

    return (
        validation_results,
        test_results,
        risk_distribution,
        shap_importance
    )


# ============================================================
# 11. CHECK REQUIRED FILES
# ============================================================

missing_files = check_required_files()

if missing_files:

    st.error(
        "Required project files are missing."
    )

    for file_path in missing_files:
        st.code(file_path)

    st.info(
        "Run notebooks 05, 06, 07 and 08 first."
    )

    st.stop()


# ============================================================
# 12. LOAD PROJECT
# ============================================================

try:

    (
        xgb_model,
        rf_model,
        logistic_model,
        scaler
    ) = load_models()

    risk_config = load_config()

    feature_columns = load_feature_columns()

    (
        validation_results,
        test_results,
        risk_distribution,
        shap_importance
    ) = load_results()

except Exception as exc:

    st.error(
        "Project files could not be loaded."
    )

    st.exception(exc)

    st.stop()


# ============================================================
# 13. RISK CONFIGURATION
# ============================================================

try:

    MEDIUM_THRESHOLD = float(
        risk_config["medium_threshold"]
    )

    HIGH_THRESHOLD = float(
        risk_config["high_threshold"]
    )

except (
    KeyError,
    TypeError,
    ValueError
) as exc:

    st.error(
        "Invalid risk-scoring configuration."
    )

    st.exception(exc)

    st.stop()


# ============================================================
# 14. FEATURE SCHEMA VALIDATION
# ============================================================

EXPECTED_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "amount_log",
    "orig_balance_zero",
    "dest_balance_zero",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]

missing_expected = [
    feature
    for feature in EXPECTED_FEATURES
    if feature not in feature_columns
]

if missing_expected:

    st.error(
        "Dashboard feature schema does not match "
        "the project model."
    )

    st.write(
        "Missing expected features:"
    )

    st.write(
        missing_expected
    )

    st.stop()


# ============================================================
# 15. RISK FUNCTIONS
# ============================================================

def get_risk_level(
    probability: float
) -> str:

    if probability >= HIGH_THRESHOLD:
        return "HIGH"

    if probability >= MEDIUM_THRESHOLD:
        return "MEDIUM"

    return "LOW"


def get_risk_score(
    probability: float
) -> float:

    return round(
        float(probability) * 100,
        2
    )


def get_recommendation(
    risk_level: str
) -> str:

    if risk_level == "HIGH":

        return (
            "Prioritize this transaction for fraud "
            "investigation."
        )

    if risk_level == "MEDIUM":

        return (
            "Send this transaction for additional review."
        )

    return (
        "Continue normal transaction monitoring."
    )


# ============================================================
# 16. SHAP / XGBOOST EXPLANATION
# ============================================================

def get_shap_contributions(
    model,
    transaction: pd.DataFrame
) -> tuple[pd.DataFrame, float]:

    dmatrix = xgb.DMatrix(
        transaction
    )

    contributions = (
        model
        .get_booster()
        .predict(
            dmatrix,
            pred_contribs=True
        )[0]
    )

    feature_values = contributions[:-1]

    base_value = float(
        contributions[-1]
    )

    explanation = pd.DataFrame({
        "Feature": transaction.columns,
        "Value": transaction.iloc[0].values,
        "SHAP_Value": feature_values
    })

    explanation["Direction"] = np.where(
        explanation["SHAP_Value"] > 0,
        "Towards Fraud",
        "Towards Legitimate"
    )

    explanation = explanation.sort_values(
        "SHAP_Value",
        key=np.abs,
        ascending=False
    )

    return (
        explanation,
        base_value
    )


# ============================================================
# 17. BUILD TRANSACTION
# ============================================================

def build_transaction(
    amount: float,
    origin_balance: float,
    destination_balance: float,
    transaction_step: int,
    transaction_type: str
) -> pd.DataFrame:
    """
    Build exactly the same feature structure used by XGBoost.
    """

    transaction = pd.DataFrame(
        0.0,
        index=[0],
        columns=feature_columns
    )

    values = {
        "step": transaction_step,
        "amount": amount,
        "oldbalanceOrg": origin_balance,
        "oldbalanceDest": destination_balance,
        "amount_log": np.log1p(amount),
        "orig_balance_zero": int(
            origin_balance == 0
        ),
        "dest_balance_zero": int(
            destination_balance == 0
        ),
    }

    for feature, value in values.items():

        if feature in transaction.columns:

            transaction.loc[
                0,
                feature
            ] = value

    type_feature = (
        f"type_{transaction_type}"
    )

    if type_feature not in transaction.columns:

        raise ValueError(
            f"Unknown transaction type feature: "
            f"{type_feature}"
        )

    transaction.loc[
        0,
        type_feature
    ] = 1

    return transaction.astype(
        "float32"
    )


# ============================================================
# 18. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title(
    "🛡️ Fraud Detection"
)

st.sidebar.caption(
    "Financial Fraud Detection Prototype"
)

st.sidebar.markdown(
    f"**User:** {st.session_state.username}"
)

st.sidebar.markdown(
    '<span class="status-online">'
    '● System Online'
    '</span>',
    unsafe_allow_html=True
)

st.sidebar.markdown("---")


page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Transaction Risk Scoring",
        "Explainability",
        "Model Performance",
        "Risk Monitoring",
        "Project Information"
    ]
)


st.sidebar.markdown("---")


if st.sidebar.button(
    "🚪 Logout",
    use_container_width=True
):

    st.session_state.authenticated = False
    st.session_state.username = None

    st.rerun()


st.sidebar.markdown("---")

st.sidebar.caption(
    "MSc Data Science Project"
)


# ============================================================
# 19. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    st.markdown(
        '<div class="main-title">'
        '🛡️ Financial Fraud Detection System'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">'
        'Intelligent Financial Transaction Monitoring'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "This prototype demonstrates an end-to-end machine-learning "
        "fraud detection and decision-support workflow."
    )

    st.info(
        "Data → Feature Engineering → Model Training → Evaluation "
        "→ Explainability → Risk Scoring → Decision Support"
    )

    st.divider()

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Selected Model",
            "XGBoost"
        )

    with col2:

        st.metric(
            "Risk Levels",
            "3"
        )

    with col3:

        st.metric(
            "Model Features",
            len(feature_columns)
        )

    with col4:

        total_transactions = int(
            risk_distribution[
                "Transactions"
            ].sum()
        )

        st.metric(
            "Evaluated Transactions",
            f"{total_transactions:,}"
        )

    st.divider()

    st.success(
        "System Status: Online • Model: XGBoost • "
        "Risk Engine: Active • Explainability: Enabled"
    )

    st.subheader(
        "Final Test Performance"
    )

    display_test_results = (
        test_results.copy()
    )

    numeric_columns = [
        "Precision",
        "Recall",
        "F1",
        "PR_AUC",
        "ROC_AUC",
        "Accuracy"
    ]

    for column in numeric_columns:

        if column in display_test_results.columns:

            display_test_results[column] = (
                display_test_results[column]
                .round(4)
            )

    st.dataframe(
        display_test_results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader(
        "Model Performance Comparison"
    )

    performance_columns = [
        column
        for column in [
            "Precision",
            "Recall",
            "F1",
            "PR_AUC"
        ]
        if column in test_results.columns
    ]

    performance = (
        test_results
        .set_index("Model")[
            performance_columns
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    performance.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel(
        "Score"
    )

    ax.set_ylim(
        0,
        1.05
    )

    ax.set_title(
        "Final Test Performance Comparison"
    )

    ax.tick_params(
        axis="x",
        rotation=0
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# 20. TRANSACTION RISK SCORING
# ============================================================

elif page == "Transaction Risk Scoring":

    st.title(
        "🔍 Transaction Risk Scoring"
    )

    st.write(
        "Generate a fraud probability, 0–100 risk score, "
        "risk level, recommended action, and explanation."
    )

    st.info(
        "Prototype decision-support demonstration. "
        "This is not a production banking authorization system."
    )

    st.subheader(
        "Demo Transaction Scenarios"
    )

    scenario = st.selectbox(
        "Select demonstration mode",
        [
            "Manual Entry",
            "Normal Payment",
            "Large Transfer",
            "Cash-Out Transaction"
        ]
    )

    # --------------------------------------------------------
    # DEMO SCENARIOS
    # --------------------------------------------------------

    if scenario == "Normal Payment":

        default_amount = 500.0
        default_origin = 10000.0
        default_destination = 0.0
        default_step = 100
        default_type = "PAYMENT"

    elif scenario == "Large Transfer":

        default_amount = 50000.0
        default_origin = 60000.0
        default_destination = 1000.0
        default_step = 300
        default_type = "TRANSFER"

    elif scenario == "Cash-Out Transaction":

        default_amount = 25000.0
        default_origin = 30000.0
        default_destination = 50000.0
        default_step = 500
        default_type = "CASH_OUT"

    else:

        default_amount = 1000.0
        default_origin = 5000.0
        default_destination = 5000.0
        default_step = 100
        default_type = "TRANSFER"

    st.divider()

    input_col1, input_col2 = (
        st.columns(2)
    )

    with input_col1:

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=default_amount,
            step=100.0
        )

        origin_balance = st.number_input(
            "Origin Account Balance",
            min_value=0.0,
            value=default_origin,
            step=500.0
        )

        transaction_step = st.number_input(
            "Transaction Step",
            min_value=1,
            max_value=743,
            value=default_step,
            step=1
        )

    with input_col2:

        destination_balance = st.number_input(
            "Destination Account Balance",
            min_value=0.0,
            value=default_destination,
            step=500.0
        )

        transaction_type = st.selectbox(
            "Transaction Type",
            [
                "CASH_IN",
                "CASH_OUT",
                "DEBIT",
                "PAYMENT",
                "TRANSFER"
            ],
            index=[
                "CASH_IN",
                "CASH_OUT",
                "DEBIT",
                "PAYMENT",
                "TRANSFER"
            ].index(default_type)
        )

    transaction = build_transaction(
        amount=amount,
        origin_balance=origin_balance,
        destination_balance=destination_balance,
        transaction_step=transaction_step,
        transaction_type=transaction_type
    )

    st.divider()

    analyze_clicked = st.button(
        "🚨 Analyze Transaction",
        type="primary",
        use_container_width=True
    )

    if analyze_clicked:

        try:

            probability = float(
                xgb_model.predict_proba(
                    transaction
                )[0, 1]
            )

            risk_score = get_risk_score(
                probability
            )

            risk_level = get_risk_level(
                probability
            )

            recommendation = (
                get_recommendation(
                    risk_level
                )
            )

            # ------------------------------------------------
            # RESULT
            # ------------------------------------------------

            st.divider()

            st.subheader(
                "Fraud Assessment"
            )

            result_col1, result_col2, result_col3 = (
                st.columns(3)
            )

            with result_col1:

                st.metric(
                    "Fraud Probability",
                    f"{probability:.2%}"
                )

            with result_col2:

                st.metric(
                    "Risk Score",
                    f"{risk_score}/100"
                )

            with result_col3:

                if risk_level == "HIGH":

                    st.error(
                        f"🔴 {risk_level} RISK"
                    )

                elif risk_level == "MEDIUM":

                    st.warning(
                        f"🟠 {risk_level} RISK"
                    )

                else:

                    st.success(
                        f"🟢 {risk_level} RISK"
                    )

            # ------------------------------------------------
            # RISK BANNER
            # ------------------------------------------------

            if risk_level == "HIGH":

                st.markdown(
                    '<div class="risk-high">'
                    '<b>HIGH RISK</b><br>'
                    'Transaction should receive priority '
                    'fraud investigation.'
                    '</div>',
                    unsafe_allow_html=True
                )

            elif risk_level == "MEDIUM":

                st.markdown(
                    '<div class="risk-medium">'
                    '<b>MEDIUM RISK</b><br>'
                    'Transaction should receive additional review.'
                    '</div>',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    '<div class="risk-low">'
                    '<b>LOW RISK</b><br>'
                    'Continue normal transaction monitoring.'
                    '</div>',
                    unsafe_allow_html=True
                )

            # ------------------------------------------------
            # DECISION SUPPORT
            # ------------------------------------------------

            st.subheader(
                "Decision Support"
            )

            decision_table = pd.DataFrame({
                "Component": [
                    "Fraud Probability",
                    "Risk Score",
                    "Risk Level",
                    "Recommended Action"
                ],
                "Result": [
                    f"{probability:.2%}",
                    f"{risk_score}/100",
                    risk_level,
                    recommendation
                ]
            })

            st.dataframe(
                decision_table,
                use_container_width=True,
                hide_index=True
            )

            # ------------------------------------------------
            # MODEL INPUT
            # ------------------------------------------------

            with st.expander(
                "View Model Input Features"
            ):

                st.dataframe(
                    transaction.T.rename(
                        columns={
                            0: "Value"
                        }
                    ),
                    use_container_width=True
                )

            # ------------------------------------------------
            # SHAP EXPLANATION
            # ------------------------------------------------

            explanation, base_value = (
                get_shap_contributions(
                    xgb_model,
                    transaction
                )
            )

            st.subheader(
                "🧠 Why Did the Model Make This Prediction?"
            )

            st.caption(
                "Positive SHAP values push the prediction "
                "towards fraud. Negative values push it "
                "towards legitimate."
            )

            st.dataframe(
                explanation.head(8),
                use_container_width=True,
                hide_index=True
            )

            plot_df = (
                explanation
                .head(8)
                .sort_values(
                    "SHAP_Value"
                )
            )

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            ax.barh(
                plot_df["Feature"],
                plot_df["SHAP_Value"]
            )

            ax.axvline(
                0,
                linestyle="--"
            )

            ax.set_xlabel(
                "SHAP Contribution"
            )

            ax.set_title(
                "Transaction-Level Explanation"
            )

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

        except Exception as exc:

            st.error(
                "Transaction analysis failed."
            )

            st.exception(exc)


# ============================================================
# 21. EXPLAINABILITY
# ============================================================

elif page == "Explainability":

    st.title(
        "🧠 Model Explainability"
    )

    st.write(
        "Explainable ML provides transparency into the factors "
        "influencing fraud predictions."
    )

    st.subheader(
        "Global Feature Importance"
    )

    st.dataframe(
        shap_importance.head(12),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    shap_summary_path = (
        FIGURES_PATH
        / "shap_summary.png"
    )

    if shap_summary_path.exists():

        st.subheader(
            "SHAP Summary"
        )

        st.image(
            str(shap_summary_path),
            caption="Global SHAP Summary",
            use_container_width=True
        )

    shap_bar_path = (
        FIGURES_PATH
        / "shap_feature_importance.png"
    )

    if shap_bar_path.exists():

        st.subheader(
            "Mean Absolute SHAP Importance"
        )

        st.image(
            str(shap_bar_path),
            caption="Global SHAP Feature Importance",
            use_container_width=True
        )

    individual_path = (
        FIGURES_PATH
        / "individual_fraud_explanation.png"
    )

    if individual_path.exists():

        st.subheader(
            "Individual Transaction Explanation"
        )

        st.image(
            str(individual_path),
            caption="Example Fraud Transaction Explanation",
            use_container_width=True
        )


# ============================================================
# 22. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title(
        "📊 Model Performance"
    )

    st.subheader(
        "Validation Performance"
    )

    st.dataframe(
        validation_results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader(
        "Final Test Performance"
    )

    st.dataframe(
        test_results,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    comparison_columns = [
        column
        for column in [
            "Precision",
            "Recall",
            "F1",
            "PR_AUC",
            "ROC_AUC"
        ]
        if column in test_results.columns
    ]

    plot_data = (
        test_results
        .set_index("Model")[
            comparison_columns
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    plot_data.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylim(
        0,
        1.05
    )

    ax.set_ylabel(
        "Score"
    )

    ax.set_title(
        "Final Model Comparison"
    )

    ax.tick_params(
        axis="x",
        rotation=0
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # ROC / PR curves
    # --------------------------------------------------------

    st.subheader(
        "Evaluation Curves"
    )

    roc_path = (
        FIGURES_PATH
        / "roc_curve_test.png"
    )

    pr_path = (
        FIGURES_PATH
        / "precision_recall_curve_test.png"
    )

    curve_col1, curve_col2 = (
        st.columns(2)
    )

    with curve_col1:

        if roc_path.exists():

            st.image(
                str(roc_path),
                caption="ROC Curve — Test Set",
                use_container_width=True
            )

        else:

            st.warning(
                "ROC curve image not found."
            )

    with curve_col2:

        if pr_path.exists():

            st.image(
                str(pr_path),
                caption="Precision-Recall Curve — Test Set",
                use_container_width=True
            )

        else:

            st.warning(
                "Precision-Recall curve image not found."
            )


# ============================================================
# 23. RISK MONITORING
# ============================================================

elif page == "Risk Monitoring":

    st.title(
        "🚨 Fraud Risk Monitoring"
    )

    st.write(
        "Distribution of transactions across the prototype "
        "risk categories."
    )

    st.subheader(
        "Risk Distribution"
    )

    st.dataframe(
        risk_distribution,
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.bar(
        risk_distribution["Risk_Level"],
        risk_distribution["Transactions"]
    )

    ax.set_xlabel(
        "Risk Level"
    )

    ax.set_ylabel(
        "Transactions"
    )

    ax.set_title(
        "Transaction Risk Distribution"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    st.subheader(
        "Risk Configuration"
    )

    config_col1, config_col2 = (
        st.columns(2)
    )

    with config_col1:

        st.metric(
            "Medium Threshold",
            f"{MEDIUM_THRESHOLD:.2f}"
        )

    with config_col2:

        st.metric(
            "High Threshold",
            f"{HIGH_THRESHOLD:.2f}"
        )

    st.caption(
        "Thresholds were selected using validation data "
        "and then applied to final test/prototype scoring."
    )


# ============================================================
# 24. PROJECT INFORMATION
# ============================================================

elif page == "Project Information":

    st.title(
        "ℹ️ Project Information"
    )

    st.markdown(
        """
        ## Financial Fraud Detection Pipeline

        ### Project Objective

        Develop a machine-learning based financial fraud detection
        and monitoring prototype.

        ### Dataset

        PaySim synthetic financial transaction dataset.

        ### Machine-Learning Models

        - Logistic Regression
        - Random Forest
        - XGBoost

        ### Explainability

        - Global SHAP feature importance
        - Transaction-level SHAP contribution analysis

        ### Risk Scoring

        - Fraud probability
        - 0–100 risk score
        - LOW / MEDIUM / HIGH classification

        ### Decision Support

        - Fraud investigation
        - Additional review
        - Normal monitoring

        ### Technology Stack

        - Python
        - Pandas
        - NumPy
        - Scikit-learn
        - XGBoost
        - imbalanced-learn
        - Streamlit
        - XGBoost native SHAP contributions

        ### Prototype Scope

        This dashboard demonstrates an intelligent fraud monitoring
        and decision-support prototype.

        It is not a production banking authorization system.
        """
    )

    st.success(
        "Prototype ready for demonstration."
    )


# ============================================================
# 25. FOOTER
# ============================================================

st.markdown(
    """
    <div class="app-footer">
        Financial Fraud Detection Prototype
        &nbsp;•&nbsp;
        MSc Data Science
        &nbsp;•&nbsp;
        Research Demonstration
    </div>
    """,
    unsafe_allow_html=True
)