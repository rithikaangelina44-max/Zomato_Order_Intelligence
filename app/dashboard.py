"""Streamlit demonstration dashboard for the existing FastAPI service."""

import csv
import re
from datetime import datetime
from pathlib import Path

import httpx
import streamlit as st


st.set_page_config(
    page_title="Zomato Order Intelligence",
    page_icon="🍽️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
CITY_OPTIONS = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER_OPTIONS = ["clear", "rain", "heavy_rain"]


class DashboardAPIError(RuntimeError):
    """An API request failed or returned an unexpected response."""


def load_report_metrics():
    """Read displayed performance figures from the saved model reports."""
    eta_report = (ROOT / "reports" / "partB_eta_model.md").read_text(
        encoding="utf-8"
    )
    cancel_report = (ROOT / "reports" / "partB_cancel_risk.md").read_text(
        encoding="utf-8"
    )

    eta_match = re.search(
        r"Test RMSE is\s+(\d+(?:\.\d+)?)\s+minutes, MAE is\s+"
        r"(\d+(?:\.\d+)?)\s+minutes, and R-squared is\s+"
        r"(\d+(?:\.\d+)?)",
        eta_report,
        flags=re.IGNORECASE,
    )
    baseline_match = re.search(
        r"baseline predicts.*?test RMSE is\s+(\d+(?:\.\d+)?)\s+minutes",
        eta_report,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cancel_match = re.search(
        r"\|\s*LogisticRegression default\s*\|\s*\d+(?:\.\d+)?\s*\|"
        r"\s*\d+(?:\.\d+)?\s*\|\s*\d+(?:\.\d+)?\s*\|\s*"
        r"(\d+(?:\.\d+)?)\s*\|",
        cancel_report,
    )
    if not eta_match or not baseline_match or not cancel_match:
        raise ValueError(
            "Could not find the expected measured metrics in the Part B reports."
        )

    return {
        "eta_rmse": float(eta_match.group(1)),
        "eta_mae": float(eta_match.group(2)),
        "eta_r_squared": float(eta_match.group(3)),
        "eta_baseline_rmse": float(baseline_match.group(1)),
        "cancel_cv_pr_auc": float(cancel_match.group(1)),
    }


@st.cache_data(show_spinner=False)
def load_order_options():
    """Read valid demo IDs and payment modes from the supplied data files."""
    restaurant_ids = set()
    with (ROOT / "data" / "restaurants.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        for row in csv.DictReader(file):
            restaurant_ids.add(int(row["restaurant_id"]))

    payment_modes = set()
    with (ROOT / "data" / "orders.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        for row in csv.DictReader(file):
            payment_mode = row.get("payment_mode", "").strip()
            if payment_mode:
                payment_modes.add(payment_mode)

    if not restaurant_ids or not payment_modes:
        raise ValueError(
            "No restaurant IDs or payment modes were found in the supplied data."
        )
    return sorted(restaurant_ids), sorted(payment_modes)


def check_api_health(base_url):
    """Return a short status message without hiding connection failures."""
    try:
        response = httpx.get(
            f"{base_url.rstrip('/')}/health",
            timeout=3.0,
        )
    except httpx.RequestError as error:
        return False, f"API unavailable: {error}"

    if response.status_code != 200:
        return False, f"API health check returned HTTP {response.status_code}."
    try:
        body = response.json()
    except ValueError:
        return False, "API health check returned invalid JSON."
    if not isinstance(body, dict) or body.get("status") != "ok":
        return False, "API health check did not report status 'ok'."
    return True, "FastAPI backend is connected."


def post_json(base_url, endpoint, payload):
    """Send a request to the existing API and surface useful errors."""
    url = f"{base_url.rstrip('/')}{endpoint}"
    try:
        response = httpx.post(url, json=payload, timeout=60.0)
    except httpx.TimeoutException as error:
        raise DashboardAPIError(
            "The API request timed out. Check that the backend is responsive "
            "and try again."
        ) from error
    except httpx.RequestError as error:
        raise DashboardAPIError(
            f"Could not connect to {url}. Start the FastAPI backend and retry. "
            f"Details: {error}"
        ) from error

    try:
        body = response.json()
    except ValueError as error:
        raise DashboardAPIError(
            f"The API returned a non-JSON response (HTTP {response.status_code})."
        ) from error

    if response.is_error:
        detail = body.get("detail", body) if isinstance(body, dict) else body
        raise DashboardAPIError(
            f"API returned HTTP {response.status_code}: {detail}"
        )
    if not isinstance(body, dict):
        raise DashboardAPIError("The API response was not a JSON object.")
    return body


def require_number(response, field_name):
    """Check that the requested API response field is numeric."""
    value = response.get(field_name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DashboardAPIError(
            f"The API response did not contain a numeric '{field_name}' value."
        )
    return float(value)


def build_order_form(prefix, restaurant_ids, payment_modes):
    """Render fields matching the FastAPI OrderRequest schema."""
    left, right = st.columns(2)
    with left:
        restaurant_id = st.selectbox(
            "Restaurant",
            restaurant_ids,
            key=f"{prefix}_restaurant_id",
            help="Select an ID from the supplied restaurants dataset.",
        )
        city = st.selectbox("City", CITY_OPTIONS, key=f"{prefix}_city")
        items = st.number_input(
            "Number of items",
            min_value=1,
            value=2,
            step=1,
            key=f"{prefix}_items",
        )
        order_value = st.number_input(
            "Order value (INR)",
            min_value=0.01,
            value=450.0,
            step=50.0,
            key=f"{prefix}_order_value_inr",
        )
        weather = st.selectbox(
            "Weather",
            WEATHER_OPTIONS,
            key=f"{prefix}_weather",
        )
    with right:
        now = datetime.now().replace(second=0, microsecond=0)
        order_date = st.date_input(
            "Order date",
            value=now.date(),
            key=f"{prefix}_order_date",
        )
        order_time = st.time_input(
            "Order time",
            value=now.time(),
            key=f"{prefix}_order_time",
        )
        payment_mode = st.selectbox(
            "Payment mode",
            payment_modes,
            key=f"{prefix}_payment_mode",
        )
        promo_used = st.selectbox(
            "Promotion used?",
            options=[0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No",
            key=f"{prefix}_promo_used",
        )
        include_distance = st.checkbox(
            "Include distance",
            value=True,
            key=f"{prefix}_include_distance",
        )
        distance_km = None
        if include_distance:
            distance_km = st.number_input(
                "Distance (km)",
                min_value=0.0,
                value=3.0,
                step=0.5,
                key=f"{prefix}_distance_km",
            )
        include_rider_load = st.checkbox(
            "Include rider load",
            value=True,
            key=f"{prefix}_include_rider_load",
        )
        rider_load = None
        if include_rider_load:
            rider_load = st.number_input(
                "Rider load",
                min_value=0.0,
                value=2.0,
                step=1.0,
                key=f"{prefix}_rider_load",
            )

    optional_ids = st.checkbox(
        "Include optional order and customer IDs",
        value=False,
        key=f"{prefix}_include_ids",
    )
    order_id = None
    customer_id = None
    if optional_ids:
        order_col, customer_col = st.columns(2)
        order_id = order_col.number_input(
            "Order ID",
            min_value=0,
            value=100001,
            step=1,
            key=f"{prefix}_order_id",
        )
        customer_id = customer_col.number_input(
            "Customer ID",
            min_value=0,
            value=1001,
            step=1,
            key=f"{prefix}_customer_id",
        )

    order_timestamp = datetime.combine(order_date, order_time)
    return {
        "order_id": int(order_id) if order_id is not None else None,
        "customer_id": int(customer_id) if customer_id is not None else None,
        "restaurant_id": int(restaurant_id),
        "order_ts": order_timestamp.isoformat(),
        "city": city,
        "items": int(items),
        "order_value_inr": float(order_value),
        "distance_km": (
            float(distance_km) if distance_km is not None else None
        ),
        "rider_load": float(rider_load) if rider_load is not None else None,
        "promo_used": int(promo_used),
        "weather": weather,
        "payment_mode": payment_mode,
    }


def render_dashboard():
    st.title("Zomato Order Intelligence Platform")
    st.caption(
        "A demonstration dashboard for delivery-time estimates, "
        "cancellation risk, and policy-based customer support."
    )

    api_base_url = st.sidebar.text_input(
        "FastAPI base URL",
        value=DEFAULT_API_BASE_URL,
        help="The dashboard sends requests to this existing FastAPI service.",
    ).strip()
    if not api_base_url:
        st.sidebar.error("Enter a FastAPI base URL.")
        return

    is_healthy, health_message = check_api_health(api_base_url)
    if is_healthy:
        st.sidebar.success(health_message)
    else:
        st.sidebar.error(health_message)
        st.sidebar.caption(
            "Start the API in a separate terminal, then refresh this page."
        )

    try:
        metrics = load_report_metrics()
        restaurant_ids, payment_modes = load_order_options()
    except (OSError, ValueError, csv.Error) as error:
        st.error(f"Could not load project reports or demo input options: {error}")
        return

    overview_tab, eta_tab, cancellation_tab, support_tab = st.tabs(
        [
            "Project Overview",
            "Delivery Time",
            "Cancellation Risk",
            "Customer Support",
        ]
    )

    with overview_tab:
        st.subheader("Project overview")
        st.write(
            "This capstone combines trained machine-learning pipelines and "
            "a local policy-support assistant behind a FastAPI service. "
            "Predictions shown here come from that API; this dashboard does "
            "not train models."
        )
        st.markdown(
            """
            **Key features**
            - Delivery-time estimation from order, city, weather, and dispatch inputs.
            - Cancellation probability with the model's saved decision threshold.
            - Customer support answers retrieved from the project's help-center policies.
            """
        )
        st.subheader("Measured model performance")
        first, second, third, fourth = st.columns(4)
        first.metric(
            "ETA test RMSE",
            f"{metrics['eta_rmse']:.2f} min",
            help=(
                "Training-mean baseline test RMSE: "
                f"{metrics['eta_baseline_rmse']:.2f} min."
            ),
        )
        second.metric("ETA test MAE", f"{metrics['eta_mae']:.2f} min")
        third.metric("ETA test R²", f"{metrics['eta_r_squared']:.3f}")
        fourth.metric(
            "Cancellation CV PR-AUC",
            f"{metrics['cancel_cv_pr_auc']:.3f}",
            help="Five-fold cross-validation metric from the cancellation report.",
        )
        st.caption(
            "Figures are read from reports/partB_eta_model.md and "
            "reports/partB_cancel_risk.md. They describe the recorded "
            "evaluation, not a guarantee of real-world performance."
        )

    with eta_tab:
        st.subheader("Delivery time prediction")
        st.write(
            "Enter order details that match the FastAPI `OrderRequest` schema. "
            "Distance and rider load can be omitted because the API accepts "
            "both as optional values."
        )
        with st.form("eta_prediction_form"):
            eta_payload = build_order_form(
                "eta", restaurant_ids, payment_modes
            )
            eta_submit = st.form_submit_button(
                "Predict delivery time",
                type="primary",
                use_container_width=True,
            )
        if eta_submit:
            try:
                with st.spinner("Requesting an ETA from the model API..."):
                    result = post_json(
                        api_base_url, "/predict/eta", eta_payload
                    )
                eta_minutes = require_number(result, "eta_minutes")
                st.success(f"Predicted delivery time: {eta_minutes:.1f} minutes")
                if "model_version" in result:
                    st.caption(f"Model version: {result['model_version']}")
            except DashboardAPIError as error:
                st.error(str(error))

    with cancellation_tab:
        st.subheader("Cancellation risk prediction")
        st.write(
            "The API returns a cancellation probability, a boolean threshold "
            "flag, and the threshold used. It does not define separate "
            "low/medium/high risk categories."
        )
        with st.form("cancellation_prediction_form"):
            cancel_payload = build_order_form(
                "cancel", restaurant_ids, payment_modes
            )
            cancel_submit = st.form_submit_button(
                "Predict cancellation risk",
                type="primary",
                use_container_width=True,
            )
        if cancel_submit:
            try:
                with st.spinner("Requesting cancellation risk from the API..."):
                    result = post_json(
                        api_base_url,
                        "/predict/cancel-risk",
                        cancel_payload,
                    )
                probability = require_number(
                    result, "cancel_probability"
                )
                threshold = require_number(result, "threshold")
                flag = result.get("flag")
                if not isinstance(flag, bool):
                    raise DashboardAPIError(
                        "The API response did not contain a boolean 'flag'."
                    )
                st.metric("Cancellation probability", f"{probability:.1%}")
                if flag:
                    st.warning(
                        f"Flagged by the model (threshold: {threshold:.1%})."
                    )
                else:
                    st.success(
                        f"Not flagged by the model "
                        f"(threshold: {threshold:.1%})."
                    )
                if "model_version" in result:
                    st.caption(f"Model version: {result['model_version']}")
            except DashboardAPIError as error:
                st.error(str(error))

    with support_tab:
        st.subheader("Customer support assistant")
        st.write(
            "Ask a question about an order or the project's supported policies. "
            "The answer and source IDs below are returned by the support API."
        )
        with st.form("support_question_form"):
            question = st.text_area(
                "Your question",
                max_chars=2000,
                placeholder="Why was my order delayed?",
                help="Enter between 1 and 2,000 characters.",
                key="support_question",
            )
            support_submit = st.form_submit_button(
                "Ask support assistant",
                type="primary",
                use_container_width=True,
            )
        if support_submit:
            if not question.strip():
                st.error("Enter a question before submitting.")
            else:
                try:
                    with st.spinner("Getting an answer from the support API..."):
                        result = post_json(
                            api_base_url,
                            "/support/ask",
                            {"question": question},
                        )
                    answer = result.get("answer")
                    refused = result.get("refused")
                    sources = result.get("sources")
                    if not isinstance(answer, str) or not isinstance(
                        refused, bool
                    ):
                        raise DashboardAPIError(
                            "The support API returned an unexpected response."
                        )
                    if refused:
                        st.warning("The support assistant declined this request.")
                    st.info(answer)
                    if isinstance(sources, list) and sources:
                        st.caption(
                            "Policy source IDs: "
                            + ", ".join(str(source) for source in sources)
                        )
                except DashboardAPIError as error:
                    st.error(str(error))


render_dashboard()
