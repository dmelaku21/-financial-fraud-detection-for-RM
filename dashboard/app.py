"""
Financial Fraud Detection & Risk Monitoring Dashboard
======================================================

MSc Data Science Research Prototype

Pipeline:
    Data
      -> Feature Engineering
      -> ML Models
      -> Validation
      -> Model Selection
      -> Independent Test
      -> Explainability
      -> Risk Scoring
      -> Investigation
      -> Decision Support

Selected final model:
    XGBoost

IMPORTANT:
    This is a research/demo prototype.
    It is NOT a production banking authorization system.
"""

from __future__ import annotations

import json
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
    page_title="Financial Fraud Monitoring",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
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
# 3. DEMO AUTHENTICATION
# ============================================================

# ------------------------------------------------------------
# Research demonstration credentials
# ------------------------------------------------------------
# These are intentionally fixed for the MSc demonstration.
#
# Username: admin
# Password: admin123
#
# This is NOT production authentication.
# ------------------------------------------------------------

DEMO_USERNAME = "admin"
DEMO_PASSWORD = "admin123"


def verify_credentials(username: str, password: str) -> bool:
    """
    Verify demonstration credentials.

    This simple authentication is intended only for
    the academic prototype/demo.
    """

    return (
        username.strip() == DEMO_USERNAME
        and password == DEMO_PASSWORD
    )


def initialize_session() -> None:
    """Initialize Streamlit session state."""

    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if "username" not in st.session_state:
        st.session_state.username = None

    if "investigation_queue" not in st.session_state:
        st.session_state.investigation_queue = []

    if "last_analysis" not in st.session_state:
        st.session_state.last_analysis = None


def logout() -> None:
    """Logout current demonstration user."""

    st.session_state.authenticated = False
    st.session_state.username = None
    st.session_state.investigation_queue = []
    st.session_state.last_analysis = None

    st.rerun()


# ============================================================
# 4. PROFESSIONAL CSS
# ============================================================

st.markdown(
    """
    <style>

    /* -------------------------------------------------------
       GLOBAL
    ------------------------------------------------------- */

    .main-title {
        font-size: 2.45rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        font-size: 1.05rem;
        color: #64748b;
        margin-bottom: 1.2rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 750;
        margin-top: 1rem;
        margin-bottom: 0.6rem;
    }

    /* -------------------------------------------------------
       LOGIN
    ------------------------------------------------------- */

    .login-card {
        max-width: 520px;
        margin: 5rem auto 2rem auto;
        padding: 2.5rem;
        border-radius: 22px;
        background: white;
        border: 1px solid #e2e8f0;
        box-shadow: 0 18px 55px rgba(15, 23, 42, 0.10);
    }

    .login-logo {
        text-align: center;
        font-size: 4.5rem;
        margin-bottom: 0.4rem;
    }

    .login-title {
        text-align: center;
        font-size: 2rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.25rem;
    }

    .login-subtitle {
        text-align: center;
        color: #64748b;
        margin-bottom: 1.8rem;
    }

    .login-security {
        text-align: center;
        color: #64748b;
        font-size: 0.82rem;
        margin-top: 1.4rem;
    }

    /* -------------------------------------------------------
       HEADER
    ------------------------------------------------------- */

    .system-header {
        padding: 1.35rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(
            90deg,
            #0f172a,
            #1e293b
        );
        color: white;
        margin-bottom: 1.4rem;
    }

    .system-header h1 {
        margin: 0;
        font-size: 2rem;
    }

    .system-header p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
    }

    /* -------------------------------------------------------
       STATUS
    ------------------------------------------------------- */

    .status-online {
        display: inline-block;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
        background: #dcfce7;
        color: #166534;
        font-weight: 700;
        font-size: 0.82rem;
    }

    /* -------------------------------------------------------
       RISK CARDS
    ------------------------------------------------------- */

    .risk-high {
        padding: 1.15rem;
        border-radius: 14px;
        background: #fff1f2;
        border-left: 6px solid #dc2626;
        margin-top: 1rem;
    }

    .risk-medium {
        padding: 1.15rem;
        border-radius: 14px;
        background: #fff7ed;
        border-left: 6px solid #ea580c;
        margin-top: 1rem;
    }

    .risk-low {
        padding: 1.15rem;
        border-radius: 14px;
        background: #f0fdf4;
        border-left: 6px solid #16a34a;
        margin-top: 1rem;
    }

    /* -------------------------------------------------------
       PIPELINE
    ------------------------------------------------------- */

    .pipeline-box {
        padding: 1.2rem;
        border: 1px solid #e2e8f0;
        border-radius: 15px;
        background: #f8fafc;
        text-align: center;
        font-weight: 650;
    }

    /* -------------------------------------------------------
       FOOTER
    ------------------------------------------------------- */

    .app-footer {
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
        text-align: center;
        color: #94a3b8;
        font-size: 0.8rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 5. LOGIN PAGE
# ============================================================

def show_login_page() -> None:
    """Display the research prototype login page."""

    st.markdown(
        "<br><br>",
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # LOGIN HEADER
    # --------------------------------------------------------

    left, center, right = st.columns([1, 2, 1])

    with center:

        st.markdown(
            "<div style='text-align:center; font-size:4rem;'>🛡️</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "<h1 style='text-align:center;'>Secure Login</h1>",
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <p style="
                text-align:center;
                color:#64748b;
                font-size:1rem;
                margin-bottom:2rem;
            ">
                Financial Fraud Detection & Risk Monitoring
            </p>
            """,
            unsafe_allow_html=True,
        )

        # ----------------------------------------------------
        # LOGIN FORM
        # ----------------------------------------------------

        with st.form(
            "login_form",
            clear_on_submit=False,
        ):

            username = st.text_input(
                "Username",
                placeholder="Enter username",
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter password",
            )

            submitted = st.form_submit_button(
                "🔐 Sign In",
                use_container_width=True,
                type="primary",
            )

            if submitted:

                if verify_credentials(
                    username,
                    password,
                ):

                    st.session_state.authenticated = True
                    st.session_state.username = (
                        username.strip()
                    )

                    st.success(
                        "Authentication successful."
                    )

                    st.rerun()

                else:

                    st.error(
                        "Invalid username or password."
                    )

        # ----------------------------------------------------
        # SECURITY INFORMATION
        # ----------------------------------------------------

        st.markdown(
            """
            <div style="
                text-align:center;
                margin-top:1.5rem;
                color:#64748b;
                font-size:0.82rem;
                line-height:1.6;
            ">
                🔒 Authorized research demonstration environment<br>
                MSc Data Science • Fraud Detection Prototype
            </div>
            """,
            unsafe_allow_html=True,
        )
# ============================================================
# 6. SESSION INITIALIZATION
# ============================================================

initialize_session()

if not st.session_state.authenticated:

    show_login_page()

    st.stop()


# ============================================================
# 7. REQUIRED FILES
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
    """Return missing required project files."""

    return [
        str(path)
        for path in REQUIRED_FILES
        if not path.exists()
    ]


missing_files = check_required_files()

if missing_files:

    st.error(
        "Required project files are missing."
    )

    st.write(
        "Please make sure the outputs from the "
        "research notebooks are available."
    )

    for file_path in missing_files:
        st.code(file_path)

    st.info(
        "Expected outputs from notebooks 05, 06, 07 and 08."
    )

    st.stop()


# ============================================================
# 8. LOAD MODELS
# ============================================================

@st.cache_resource
def load_models():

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
        scaler,
    )


# ============================================================
# 9. LOAD RISK CONFIGURATION
# ============================================================

@st.cache_data
def load_config():

    with open(
        MODEL_PATH / "risk_scoring_config.json",
        "r",
        encoding="utf-8",
    ) as file:

        config = json.load(file)

    if isinstance(config, list):

        if not config:
            raise ValueError(
                "Risk configuration is empty."
            )

        config = config[0]

    if not isinstance(config, dict):

        raise ValueError(
            "Risk configuration must be a JSON object."
        )

    return config


# ============================================================
# 10. LOAD FEATURE SCHEMA
# ============================================================

@st.cache_data
def load_feature_columns():

    with open(
        MODEL_PATH / "feature_columns.json",
        "r",
        encoding="utf-8",
    ) as file:

        columns = json.load(file)

    if not isinstance(columns, list):

        raise ValueError(
            "feature_columns.json must contain a list."
        )

    return columns


# ============================================================
# 11. LOAD RESEARCH RESULTS
# ============================================================

@st.cache_data
def load_results():

    validation_results = pd.read_csv(
        TABLES_PATH / "model_validation_results.csv"
    )

    test_results = pd.read_csv(
        TABLES_PATH / "final_test_results.csv"
    )

    risk_distribution = pd.read_csv(
        TABLES_PATH / "risk_distribution.csv"
    )

    shap_importance = pd.read_csv(
        TABLES_PATH / "shap_feature_importance.csv"
    )

    return (
        validation_results,
        test_results,
        risk_distribution,
        shap_importance,
    )


# ============================================================
# 12. LOAD PROJECT
# ============================================================

try:

    (
        xgb_model,
        rf_model,
        logistic_model,
        scaler,
    ) = load_models()

    risk_config = load_config()

    feature_columns = load_feature_columns()

    (
        validation_results,
        test_results,
        risk_distribution,
        shap_importance,
    ) = load_results()

except Exception as exc:

    st.error(
        "Project files could not be loaded."
    )

    st.exception(exc)

    st.stop()


# ============================================================
# 13. FINAL MODEL DECISION
# ============================================================

# IMPORTANT:
# XGBoost was selected using validation performance.
# The test set is NOT used to select the final model.

FINAL_MODEL_NAME = "XGBoost"


# ============================================================
# 14. RISK CONFIGURATION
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
    ValueError,
) as exc:

    st.error(
        "Invalid risk-scoring configuration."
    )

    st.exception(exc)

    st.stop()


# ============================================================
# 15. FEATURE SCHEMA VALIDATION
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
        "the trained model."
    )

    st.write(
        "Missing expected features:"
    )

    st.write(
        missing_expected
    )

    st.stop()


# ============================================================
# 16. RISK FUNCTIONS
# ============================================================

def get_risk_level(probability: float) -> str:

    if probability >= HIGH_THRESHOLD:
        return "HIGH"

    if probability >= MEDIUM_THRESHOLD:
        return "MEDIUM"

    return "LOW"


def get_risk_score(probability: float) -> float:

    return round(
        float(probability) * 100,
        2,
    )


def get_recommendation(risk_level: str) -> str:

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
# 17. SHAP / XGBOOST EXPLANATION
# ============================================================

def get_shap_contributions(
    model,
    transaction: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:

    dmatrix = xgb.DMatrix(
        transaction
    )

    contributions = (
        model
        .get_booster()
        .predict(
            dmatrix,
            pred_contribs=True,
        )[0]
    )

    feature_values = contributions[:-1]

    base_value = float(
        contributions[-1]
    )

    explanation = pd.DataFrame(
        {
            "Feature": transaction.columns,
            "Value": transaction.iloc[0].values,
            "Contribution": feature_values,
        }
    )

    explanation["Direction"] = np.where(
        explanation["Contribution"] > 0,
        "Towards Fraud",
        "Towards Legitimate",
    )

    explanation = explanation.sort_values(
        "Contribution",
        key=np.abs,
        ascending=False,
    )

    return (
        explanation,
        base_value,
    )


# ============================================================
# 18. BUILD TRANSACTION
# ============================================================

def build_transaction(
    amount: float,
    origin_balance: float,
    destination_balance: float,
    transaction_step: int,
    transaction_type: str,
) -> pd.DataFrame:
    """
    Construct exactly the feature schema expected by the
    trained XGBoost model.
    """

    transaction = pd.DataFrame(
        0.0,
        index=[0],
        columns=feature_columns,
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
                feature,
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
        type_feature,
    ] = 1

    return transaction.astype(
        "float32"
    )


# ============================================================
# 19. ADD TRANSACTION TO INVESTIGATION QUEUE
# ============================================================

def add_to_investigation_queue(
    amount: float,
    transaction_type: str,
    probability: float,
    risk_score: float,
    risk_level: str,
    recommendation: str,
) -> None:

    transaction_id = (
        f"DEMO-{len(st.session_state.investigation_queue) + 1:04d}"
    )

    record = {
        "Transaction ID": transaction_id,
        "Amount": round(amount, 2),
        "Type": transaction_type,
        "Fraud Probability": round(
            probability,
            4,
        ),
        "Risk Score": round(
            risk_score,
            2,
        ),
        "Risk Level": risk_level,
        "Recommended Action": recommendation,
    }

    st.session_state.investigation_queue.append(
        record
    )


# ============================================================
# 20. SIDEBAR
# ============================================================

st.sidebar.markdown(
    """
    <div style="
        font-size:1.45rem;
        font-weight:800;
        margin-bottom:0.2rem;
    ">
        🛡️ Fraud Monitoring
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.caption(
    "Intelligent Financial Transaction Monitoring"
)

st.sidebar.markdown(
    f"👤 **User:** {st.session_state.username}"
)

st.sidebar.markdown(
    '<span class="status-online">● SYSTEM ONLINE</span>',
    unsafe_allow_html=True,
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "SYSTEM NAVIGATION",
    [
        "🏠 Executive Dashboard",
        "🔍 Transaction Risk Scoring",
        "🧠 Explainable AI",
        "📋 Transaction Investigation",
        "📊 Model Performance",
        "🚨 Risk Monitoring",
        "ℹ️ Project & Methodology",
    ],
)

st.sidebar.markdown("---")

if st.sidebar.button(
    "🚪 Logout",
    use_container_width=True,
):

    logout()

st.sidebar.markdown("---")

st.sidebar.caption(
    "MSc Data Science Research Prototype"
)

# ============================================================
# 21. EXECUTIVE DASHBOARD
# ============================================================

if page == "🏠 Executive Dashboard":

    # --------------------------------------------------------
    # PAGE HEADER
    # --------------------------------------------------------

    st.title(
        "🛡️ Financial Fraud Detection & Risk Monitoring"
    )

    st.caption(
        "Intelligent machine-learning based transaction "
        "monitoring and explainable decision support"
    )

    st.info(
        "This research prototype demonstrates the complete "
        "fraud detection workflow from data preparation to "
        "risk-based investigation support."
    )

    # --------------------------------------------------------
    # SYSTEM PIPELINE
    # --------------------------------------------------------

    st.subheader(
        "End-to-End Analytical Pipeline"
    )

    pipeline_cols = st.columns(7)

    pipeline_steps = [
        "📥 Data",
        "⚙️ Features",
        "🤖 ML",
        "📊 Evaluation",
        "🧠 Explainability",
        "🎯 Risk Score",
        "📋 Investigation",
    ]

    for column, label in zip(
        pipeline_cols,
        pipeline_steps,
    ):

        with column:

            st.markdown(
                f"""
                <div class="pipeline-box">
                    {label}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    total_transactions = int(
        risk_distribution["Transactions"].sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "System Status",
            "ACTIVE",
        )

    with col2:

        st.metric(
            "Selected Model",
            FINAL_MODEL_NAME,
        )

    with col3:

        st.metric(
            "Model Features",
            len(feature_columns),
        )

    with col4:

        st.metric(
            "Evaluated Transactions",
            f"{total_transactions:,}",
        )

    st.divider()

    # --------------------------------------------------------
    # MODEL SELECTION METHODOLOGY
    # --------------------------------------------------------

    st.success(
        "Model selection: Validation Set → XGBoost selected → "
        "Model locked → Independent Test Evaluation"
    )

    # --------------------------------------------------------
    # FINAL TEST PERFORMANCE
    # --------------------------------------------------------

    st.subheader(
        "Final Test Performance"
    )

    display_test_results = test_results.copy()

    for column in [
        "Precision",
        "Recall",
        "F1",
        "PR_AUC",
        "ROC_AUC",
        "Accuracy",
    ]:

        if column in display_test_results.columns:

            display_test_results[column] = (
                display_test_results[column]
                .round(4)
            )

    st.dataframe(
        display_test_results,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "The final test set is presented only as an "
        "independent evaluation and was not used for model selection."
    )

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    st.subheader(
        "Model Performance Comparison"
    )

    performance_columns = [
        column
        for column in [
            "Precision",
            "Recall",
            "F1",
            "PR_AUC",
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
        ax=ax,
    )

    ax.set_ylabel(
        "Score"
    )

    ax.set_ylim(
        0,
        1.05,
    )

    ax.set_title(
        "Independent Test Performance"
    )

    ax.tick_params(
        axis="x",
        rotation=0,
    )

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True,
    )

    plt.close(fig)


# ============================================================
# 22. TRANSACTION RISK SCORING
# ============================================================

elif page == "🔍 Transaction Risk Scoring":

    st.title(
        "🔍 Transaction Risk Scoring"
    )

    st.write(
        "Analyze an individual transaction using the locked "
        "XGBoost fraud-risk model."
    )

    st.info(
        "Demonstration scenarios are based on the PaySim "
        "feature space. They are not real banking transactions."
    )

    # --------------------------------------------------------
    # SCENARIO
    # --------------------------------------------------------

    scenario = st.selectbox(
        "Demo Scenario",
        [
            "Custom Transaction",
            "Normal Payment",
            "High-Risk Transfer",
            "Zero-Balance Transfer",
            "Cash-Out Transaction",
        ],
    )

    if scenario == "Normal Payment":

        default_amount = 250.0
        default_origin = 5000.0
        default_destination = 3000.0
        default_step = 100
        default_type = "PAYMENT"

    elif scenario == "High-Risk Transfer":

        default_amount = 45000.0
        default_origin = 45000.0
        default_destination = 0.0
        default_step = 500
        default_type = "TRANSFER"

    elif scenario == "Zero-Balance Transfer":

        default_amount = 30000.0
        default_origin = 0.0
        default_destination = 0.0
        default_step = 600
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

    input_col1, input_col2 = st.columns(2)

    with input_col1:

        amount = st.number_input(
            "Transaction Amount",
            min_value=0.0,
            value=float(default_amount),
            step=100.0,
        )

        origin_balance = st.number_input(
            "Origin Account Balance",
            min_value=0.0,
            value=float(default_origin),
            step=500.0,
        )

        transaction_step = st.number_input(
            "Transaction Step",
            min_value=1,
            max_value=743,
            value=int(default_step),
            step=1,
        )

    with input_col2:

        destination_balance = st.number_input(
            "Destination Account Balance",
            min_value=0.0,
            value=float(default_destination),
            step=500.0,
        )

        transaction_types = [
            "CASH_IN",
            "CASH_OUT",
            "DEBIT",
            "PAYMENT",
            "TRANSFER",
        ]

        transaction_type = st.selectbox(
            "Transaction Type",
            transaction_types,
            index=transaction_types.index(
                default_type
            ),
        )

    transaction = build_transaction(
        amount=amount,
        origin_balance=origin_balance,
        destination_balance=destination_balance,
        transaction_step=transaction_step,
        transaction_type=transaction_type,
    )

    st.divider()

    analyze_clicked = st.button(
        "🚨 ANALYZE TRANSACTION",
        type="primary",
        use_container_width=True,
    )

    if analyze_clicked:

        try:

            # ------------------------------------------------
            # MODEL PREDICTION
            # ------------------------------------------------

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
            # SAVE LAST ANALYSIS
            # ------------------------------------------------

            st.session_state.last_analysis = {
                "probability": probability,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "recommendation": recommendation,
            }

            # ------------------------------------------------
            # ADD TO INVESTIGATION
            # ------------------------------------------------

            add_to_investigation_queue(
                amount=amount,
                transaction_type=transaction_type,
                probability=probability,
                risk_score=risk_score,
                risk_level=risk_level,
                recommendation=recommendation,
            )

            # ------------------------------------------------
            # RESULTS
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
                    f"{probability:.2%}",
                )

            with result_col2:

                st.metric(
                    "Risk Score",
                    f"{risk_score}/100",
                )

            with result_col3:

                if risk_level == "HIGH":

                    st.error(
                        "🔴 HIGH RISK"
                    )

                elif risk_level == "MEDIUM":

                    st.warning(
                        "🟠 MEDIUM RISK"
                    )

                else:

                    st.success(
                        "🟢 LOW RISK"
                    )

            # ------------------------------------------------
            # RISK BANNER
            # ------------------------------------------------

            if risk_level == "HIGH":

                st.markdown(
                    """
                    <div class="risk-high">

                    <b>🔴 HIGH RISK TRANSACTION</b><br>

                    This transaction should receive
                    priority fraud investigation.

                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            elif risk_level == "MEDIUM":

                st.markdown(
                    """
                    <div class="risk-medium">

                    <b>🟠 MEDIUM RISK TRANSACTION</b><br>

                    This transaction should receive
                    additional review.

                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            else:

                st.markdown(
                    """
                    <div class="risk-low">

                    <b>🟢 LOW RISK TRANSACTION</b><br>

                    Continue normal transaction monitoring.

                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # ------------------------------------------------
            # DECISION SUPPORT
            # ------------------------------------------------

            st.subheader(
                "Decision Support"
            )

            decision_table = pd.DataFrame(
                {
                    "Component": [
                        "Fraud Probability",
                        "Risk Score",
                        "Risk Level",
                        "Recommended Action",
                    ],
                    "Result": [
                        f"{probability:.2%}",
                        f"{risk_score}/100",
                        risk_level,
                        recommendation,
                    ],
                }
            )

            st.dataframe(
                decision_table,
                use_container_width=True,
                hide_index=True,
            )

            # ------------------------------------------------
            # MODEL INPUT
            # ------------------------------------------------

            with st.expander(
                "View Model Input Features"
            ):

                st.dataframe(
                    transaction.T.rename(
                        columns={0: "Value"}
                    ),
                    use_container_width=True,
                )

            # ------------------------------------------------
            # EXPLANATION
            # ------------------------------------------------

            explanation, base_value = (
                get_shap_contributions(
                    xgb_model,
                    transaction,
                )
            )

            st.subheader(
                "🧠 Why Did the Model Make This Prediction?"
            )

            st.caption(
                "Positive contributions increase the model's "
                "fraud-oriented prediction score; negative "
                "contributions move it toward the legitimate class."
            )

            st.dataframe(
                explanation.head(10),
                use_container_width=True,
                hide_index=True,
            )

            # ------------------------------------------------
            # LOCAL EXPLANATION CHART
            # ------------------------------------------------

            plot_df = (
                explanation
                .head(8)
                .sort_values(
                    "Contribution"
                )
            )

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            ax.barh(
                plot_df["Feature"],
                plot_df["Contribution"],
            )

            ax.axvline(
                0,
                linestyle="--",
            )

            ax.set_xlabel(
                "Model Contribution"
            )

            ax.set_title(
                "Transaction-Level Explanation"
            )

            plt.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True,
            )

            plt.close(fig)

            st.success(
                "Transaction added to the investigation queue."
            )

        except Exception as exc:

            st.error(
                "Transaction analysis failed."
            )

            st.exception(exc)


# ============================================================
# 23. EXPLAINABLE AI
# ============================================================

elif page == "🧠 Explainable AI":

    st.title(
        "🧠 Explainable AI"
    )

    st.write(
        "The explainability layer provides transparency into "
        "the factors influencing fraud predictions."
    )

    st.info(
        "The dashboard uses the native XGBoost contribution "
        "method used in the project implementation."
    )

    st.subheader(
        "Global Feature Importance"
    )

    st.dataframe(
        shap_importance.head(15),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    shap_summary_path = (
        FIGURES_PATH / "shap_summary.png"
    )

    if shap_summary_path.exists():

        st.subheader(
            "Global SHAP Summary"
        )

        st.image(
            str(shap_summary_path),
            caption="Global Feature Contribution",
            use_container_width=True,
        )

    shap_bar_path = (
        FIGURES_PATH / "shap_feature_importance.png"
    )

    if shap_bar_path.exists():

        st.subheader(
            "Mean Absolute Feature Importance"
        )

        st.image(
            str(shap_bar_path),
            caption="Global Feature Importance",
            use_container_width=True,
        )

    individual_path = (
        FIGURES_PATH
        / "individual_fraud_explanation.png"
    )

    if individual_path.exists():

        st.subheader(
            "Example Individual Explanation"
        )

        st.image(
            str(individual_path),
            caption="Example Transaction Explanation",
            use_container_width=True,
        )

    st.divider()

    st.subheader(
        "Interpretation"
    )

    st.markdown(
        """
        **Global explanation**

        Shows which features generally have the strongest
        influence on fraud-risk predictions.

        **Local explanation**

        Shows which features contributed to the prediction
        of an individual transaction.

        **Decision-support value**

        Explainability helps an analyst understand why a
        transaction received a particular risk assessment.
        """
    )


# ============================================================
# 24. TRANSACTION INVESTIGATION
# ============================================================

elif page == "📋 Transaction Investigation":

    st.title(
        "📋 Transaction Investigation"
    )

    st.write(
        "Investigation queue for transactions analyzed through "
        "the prototype risk-scoring interface."
    )

    queue = st.session_state.investigation_queue

    if not queue:

        st.info(
            "No transactions have been analyzed yet. "
            "Go to Transaction Risk Scoring and analyze "
            "a demonstration transaction."
        )

    else:

        queue_df = pd.DataFrame(queue)

        # ----------------------------------------------------
        # INVESTIGATION KPIs
        # ----------------------------------------------------

        total = len(queue_df)

        high_count = int(
            (queue_df["Risk Level"] == "HIGH").sum()
        )

        medium_count = int(
            (queue_df["Risk Level"] == "MEDIUM").sum()
        )

        low_count = int(
            (queue_df["Risk Level"] == "LOW").sum()
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            st.metric(
                "Investigated",
                total,
            )

        with c2:

            st.metric(
                "High Risk",
                high_count,
            )

        with c3:

            st.metric(
                "Medium Risk",
                medium_count,
            )

        with c4:

            st.metric(
                "Low Risk",
                low_count,
            )

        st.divider()

        # ----------------------------------------------------
        # FILTER
        # ----------------------------------------------------

        selected_risk = st.selectbox(
            "Filter by Risk Level",
            [
                "ALL",
                "HIGH",
                "MEDIUM",
                "LOW",
            ],
        )

        filtered_df = queue_df.copy()

        if selected_risk != "ALL":

            filtered_df = filtered_df[
                filtered_df["Risk Level"]
                == selected_risk
            ]

        st.subheader(
            "Investigation Queue"
        )

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()

        st.subheader(
            "Investigation Principle"
        )

        st.info(
            "The purpose of the investigation queue is to "
            "prioritize suspicious transactions for analyst "
            "review rather than treating the ML prediction "
            "as an automatic final decision."
        )

        if st.button(
            "🗑️ Clear Investigation Queue"
        ):

            st.session_state.investigation_queue = []

            st.rerun()


# ============================================================
# 25. MODEL PERFORMANCE
# ============================================================

elif page == "📊 Model Performance":

    st.title(
        "📊 Model Performance"
    )

    # --------------------------------------------------------
    # MODEL SELECTION METHODOLOGY
    # --------------------------------------------------------

    st.subheader(
        "Model Selection Methodology"
    )

    st.success(
        "Validation data → XGBoost selected → Model locked → "
        "Independent test evaluation"
    )

    st.write(
        "The final model was selected using validation "
        "performance. The independent test dataset was not "
        "used for model selection."
    )

    st.subheader(
        "Validation Performance"
    )

    st.dataframe(
        validation_results.round(4),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # --------------------------------------------------------
    # FINAL TEST
    # --------------------------------------------------------

    st.subheader(
        "Independent Final Test Performance"
    )

    st.dataframe(
        test_results.round(4),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Test results are reported for independent evaluation only."
    )

    st.divider()

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    comparison_columns = [
        column
        for column in [
            "Precision",
            "Recall",
            "F1",
            "PR_AUC",
            "ROC_AUC",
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
        ax=ax,
    )

    ax.set_ylim(
        0,
        1.05,
    )

    ax.set_ylabel(
        "Score"
    )

    ax.set_title(
        "Independent Test Model Comparison"
    )

    ax.tick_params(
        axis="x",
        rotation=0,
    )

    plt.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True,
    )

    plt.close(fig)

    # --------------------------------------------------------
    # ROC / PR CURVES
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

    curve_col1, curve_col2 = st.columns(2)

    with curve_col1:

        if roc_path.exists():

            st.image(
                str(roc_path),
                caption="ROC Curve — Independent Test Set",
                use_container_width=True,
            )

        else:

            st.warning(
                "ROC curve image not found."
            )

    with curve_col2:

        if pr_path.exists():

            st.image(
                str(pr_path),
                caption="Precision-Recall Curve — Independent Test Set",
                use_container_width=True,
            )

        else:

            st.warning(
                "Precision-Recall curve image not found."
            )


# ============================================================
# 26. RISK MONITORING
# ============================================================

elif page == "🚨 Risk Monitoring":

    st.title(
        "🚨 Fraud Risk Monitoring"
    )

    st.write(
        "Monitoring view of transactions across the "
        "defined operational risk categories."
    )

    # --------------------------------------------------------
    # RISK COUNTS
    # --------------------------------------------------------

    if "Risk_Level" in risk_distribution.columns:

        for risk in [
            "HIGH",
            "MEDIUM",
            "LOW",
        ]:

            row = risk_distribution[
                risk_distribution["Risk_Level"]
                == risk
            ]

            if not row.empty:

                count = int(
                    row["Transactions"].iloc[0]
                )

                if risk == "HIGH":

                    st.error(
                        f"🔴 HIGH RISK — {count:,} transactions"
                    )

                elif risk == "MEDIUM":

                    st.warning(
                        f"🟠 MEDIUM RISK — {count:,} transactions"
                    )

                else:

                    st.success(
                        f"🟢 LOW RISK — {count:,} transactions"
                    )

    st.divider()

    st.subheader(
        "Risk Distribution"
    )

    st.dataframe(
        risk_distribution,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # CHART
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.bar(
        risk_distribution["Risk_Level"],
        risk_distribution["Transactions"],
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

    st.pyplot(
        fig,
        use_container_width=True,
    )

    plt.close(fig)

    st.divider()

    # --------------------------------------------------------
    # THRESHOLDS
    # --------------------------------------------------------

    st.subheader(
        "Risk Configuration"
    )

    config_col1, config_col2 = st.columns(2)

    with config_col1:

        st.metric(
            "Medium Threshold",
            f"{MEDIUM_THRESHOLD:.4f}",
        )

    with config_col2:

        st.metric(
            "High Threshold",
            f"{HIGH_THRESHOLD:.4f}",
        )

    st.caption(
        "Risk thresholds are loaded from the project's "
        "risk-scoring configuration."
    )


# ============================================================
# 27. PROJECT & METHODOLOGY
# ============================================================

elif page == "ℹ️ Project & Methodology":

    st.title(
        "ℹ️ Project & Methodology"
    )

    st.markdown(
        """
        ## Financial Fraud Detection Pipeline

        ### Project Objective

        Develop a machine-learning based financial fraud
        detection and monitoring prototype capable of producing
        fraud-risk scores and explainable decision support.

        ---

        ### Dataset

        **PaySim Synthetic Financial Transaction Dataset**

        The dataset provides the transaction-level feature space
        used by the research prototype.

        ---

        ### Machine-Learning Models

        Three models were evaluated:

        - Logistic Regression — baseline
        - Random Forest
        - XGBoost

        ---

        ### Model Selection

        The methodology follows:

        **Training**
        ↓

        **Validation**
        ↓

        **Model Selection**
        ↓

        **XGBoost**
        ↓

        **Model Locked**
        ↓

        **Independent Test Evaluation**

        The test dataset is not used to select the final model.

        ---

        ### Explainable AI

        The prototype provides:

        - Global feature importance
        - SHAP-based feature contribution analysis
        - Transaction-level explanation

        ---

        ### Risk Scoring

        Model probability is transformed into:

        **Fraud Probability**
        ↓
        **0–100 Risk Score**
        ↓
        **LOW / MEDIUM / HIGH**

        ---

        ### Decision Support

        The system supports:

        - Normal transaction monitoring
        - Additional transaction review
        - Priority fraud investigation
        - Analyst-oriented investigation queues

        ---

        ### Technology Stack

        - Python
        - Pandas
        - NumPy
        - Scikit-learn
        - XGBoost
        - imbalanced-learn
        - Streamlit
        - Matplotlib
        - Joblib

        ---

        ### System Architecture

        **Data**

        ↓

        **Feature Engineering**

        ↓

        **Machine Learning**

        ↓

        **Validation**

        ↓

        **XGBoost Selection**

        ↓

        **Independent Test**

        ↓

        **Explainability**

        ↓

        **Risk Scoring**

        ↓

        **Investigation**

        ↓

        **Decision Support**

        ---

        ### Prototype Scope

        This dashboard is an MSc Data Science research
        demonstration and decision-support prototype.

        It is **not** a production banking authorization system,
        real-time banking switch, or real customer transaction
        processing platform.
        """
    )

    st.success(
        "Research prototype ready for academic demonstration."
    )


# ============================================================
# 28. FOOTER
# ============================================================

st.markdown(
    """
    <div class="app-footer">
        🛡️ Financial Fraud Detection & Risk Monitoring
        &nbsp;•&nbsp;
        MSc Data Science Research Prototype
    </div>
    """,
    unsafe_allow_html=True,
)