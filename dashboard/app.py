from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_real import ALL_FEATURES, DATASET_YEAR, TARGET, load_dataset
from src.models import MODEL_NAMES, train_all_models
from src.preprocessing import build_preprocessor, chronological_split
from src.streaming import StreamingPredictor, simulate_stream

OUTPUT_DIR = Path("output")
MODEL_DIR = OUTPUT_DIR / "models"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"

ROUTE_TYPE_COLORS = {
    "bus": "#1f77b4",
    "streetcar": "#ff7f0e",
    "subway": "#2ca02c",
}

st.set_page_config(
    page_title="TTC Delay Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2.5rem; font-weight: 700; color: #1f3b57; margin-bottom: 0.25rem; }
    .sub-header { font-size: 1.1rem; color: #5a6b7d; margin-bottom: 2rem; }
    .kpi-card { background: linear-gradient(135deg, #1f3b57 0%, #2a527e 100%);
        padding: 1.25rem; border-radius: 10px; color: white; text-align: center; margin-bottom: 1rem; }
    .kpi-value { font-size: 2rem; font-weight: 700; }
    .kpi-label { font-size: 0.9rem; opacity: 0.9; }
    .section-title { font-size: 1.4rem; font-weight: 600; color: #1f3b57; margin-top: 2rem;
        margin-bottom: 1rem; border-left: 4px solid #1f77b4; padding-left: 0.75rem; }
    .route-badge { display: inline-block; padding: 0.2rem 0.6rem; border-radius: 12px;
        font-size: 0.8rem; font-weight: 600; color: white; margin-right: 0.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _ensure_models() -> None:
    """Train + save models on the real TTC data if no saved pipelines exist."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not PREPROCESSOR_PATH.exists():
        with st.spinner("Training models on real TTC data (first run, may take a minute)..."):
            df = load_dataset(DATASET_YEAR)
            X_train, X_test, y_train, y_test, _, _ = chronological_split(df)
            preprocessor = build_preprocessor(ALL_FEATURES)
            pipelines, _ = train_all_models(preprocessor, X_train, y_train, X_test, y_test)
            joblib.dump(preprocessor, PREPROCESSOR_PATH)
            for name, pipe in pipelines.items():
                joblib.dump(pipe, MODEL_DIR / f"{name.lower().replace(' ', '_')}.pkl")


def _load_pipelines() -> dict:
    pipelines = {}
    for name in MODEL_NAMES:
        p = MODEL_DIR / f"{name.lower().replace(' ', '_')}.pkl"
        if p.exists():
            pipelines[name] = joblib.load(p)
    return pipelines


def _route_badge(route_type: str) -> str:
    color = ROUTE_TYPE_COLORS.get(route_type, "#95a5a6")
    return (
        f'<span class="route-badge" style="background-color:{color}">'
        f"{route_type.title()}</span>"
    )


def main() -> None:
    st.markdown('<div class="main-header"> TTC Delay Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Real TTC open-data delay records (2024) | '
        'Imbalance-aware ML | Real-data replay</div>',
        unsafe_allow_html=True,
    )

    _ensure_models()
    pipelines = _load_pipelines()
    preprocessor = joblib.load(PREPROCESSOR_PATH) if PREPROCESSOR_PATH.exists() else None

    if not pipelines or preprocessor is None:
        st.error("Models not available. Run `python main.py` to train first.")
        return

    # ------------------------------------------------------------------ #
    # Sidebar
    # ------------------------------------------------------------------ #
    st.sidebar.header("Replay controls")
    n_records = st.sidebar.slider("Real records to replay", 50, 2000, 500, step=50)
    speed = st.sidebar.selectbox("Replay speed", ["Fast", "Medium", "Slow"], index=0)
    delay_map = {"Fast": 0.0, "Medium": 0.01, "Slow": 0.05}
    run_stream = st.sidebar.button("Start / Restart Replay", type="primary")

    model_names = list(pipelines.keys())
    selected_models = st.sidebar.multiselect(
        "Models to display", model_names, default=model_names
    )
    show_route_type = st.sidebar.multiselect(
        "Filter by mode", ["bus", "streetcar", "subway"],
        default=["bus", "streetcar", "subway"],
    )

    # Real chronological test set (replayed in time order).
    df = load_dataset(DATASET_YEAR)
    _, test_df, _, _, _, _ = chronological_split(df)
    test_df = test_df.sort_values("timestamp").reset_index(drop=True)

    if "history" not in st.session_state or run_stream:
        st.session_state.history = []
        st.session_state.predictor = StreamingPredictor(window_size=200)
        for name in model_names:
            st.session_state.predictor.register_model(name)
        st.session_state.streamed = False

    predictor: StreamingPredictor = st.session_state.predictor

    if run_stream or not st.session_state.streamed:
        records = test_df.head(n_records).to_dict("records")
        results = simulate_stream(
            records, pipelines, predictor, delay_seconds=delay_map[speed]
        )
        st.session_state.history = results
        st.session_state.streamed = True

    history = predictor.to_dataframe()
    if history.empty:
        st.info("Click 'Start / Restart Replay' to replay real records.")
        return

    if show_route_type and "route_type" in history.columns:
        history = history[history["route_type"].isin(show_route_type)]

    # KPI row
    st.markdown('<div class="section-title"> Replay KPIs (real test records)</div>', unsafe_allow_html=True)
    total = len(history)
    true_delayed = int(history[TARGET].sum()) if TARGET in history else 0
    delay_rate = (true_delayed / total * 100) if total else 0.0
    avg_delay = history["delay_minutes"].mean() if "delay_minutes" in history else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{total}</div>'
            f'<div class="kpi-label">Records Replayed</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{true_delayed}</div>'
            f'<div class="kpi-label">Delayed Incidents</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{delay_rate:.1f}%</div>'
            f'<div class="kpi-label">Delay Rate</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{avg_delay:.1f}</div>'
            f'<div class="kpi-label">Avg Delay (min)</div></div>',
            unsafe_allow_html=True,
        )

    # Per-model predicted delay rates
    st.markdown('<div class="section-title"> Model Delay Rates (rolling window)</div>', unsafe_allow_html=True)
    if selected_models:
        cols = st.columns(min(len(selected_models), 4))
        for i, name in enumerate(selected_models):
            with cols[i % len(cols)]:
                st.metric(name, f"{predictor.recent_delay_rate(name):.2%}")

    # Charts
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-title"> Delay Minutes Over Time</div>', unsafe_allow_html=True)
        if "timestamp" in history.columns and "delay_minutes" in history.columns:
            h = history.copy()
            h["timestamp"] = pd.to_datetime(h["timestamp"])
            fig = px.line(
                h.sort_values("timestamp"),
                x="timestamp",
                y="delay_minutes",
                color="route_type" if "route_type" in h.columns else None,
                color_discrete_map=ROUTE_TYPE_COLORS,
                title="Real delay minutes by mode",
            )
            fig.update_layout(hovermode="x unified", height=350)
            st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-title"> Predicted Delay Share by Model</div>', unsafe_allow_html=True)
        if selected_models:
            shares = {name: predictor.recent_delay_rate(name) for name in selected_models}
            fig2 = go.Figure(
                data=[go.Bar(x=list(shares.keys()), y=list(shares.values()), marker_color="#1f77b4")]
            )
            fig2.update_layout(yaxis_tickformat=".0%", height=350, xaxis_tickangle=-15)
            st.plotly_chart(fig2, use_container_width=True)

    # Mode breakdown
    st.markdown('<div class="section-title"> Mode Breakdown</div>', unsafe_allow_html=True)
    if "route_type" in history.columns:
        vc_counts = history["route_type"].value_counts()
        vc_delayed = history[history[TARGET] == 1]["route_type"].value_counts()
        vc_df = pd.DataFrame(
            {
                "Mode": vc_counts.index,
                "Total Records": vc_counts.values,
                "Delayed": [int(vc_delayed.get(cls, 0)) for cls in vc_counts.index],
            }
        )
        vc_df["Delay Rate"] = (vc_df["Delayed"] / vc_df["Total Records"] * 100).round(1)

        c1, c2 = st.columns(2)
        with c1:
            st.dataframe(vc_df, use_container_width=True, hide_index=True)
        with c2:
            fig3 = px.pie(
                vc_df, names="Mode", values="Total Records", color="Mode",
                color_discrete_map=ROUTE_TYPE_COLORS, title="Records by mode", height=350,
            )
            st.plotly_chart(fig3, use_container_width=True)

    # Recent records table
    st.markdown('<div class="section-title"> Recent Records</div>', unsafe_allow_html=True)
    display_cols = [
        c
        for c in [
            "timestamp", "vehicle_id", "route_type", "route_id", "direction",
            "weather_condition", "event_type", "is_peak_hour", "delay_minutes", TARGET,
        ]
        if c in history.columns
    ] + [f"pred_{m.replace(' ', '_')}" for m in selected_models if f"pred_{m.replace(' ', '_')}" in history.columns]

    show_df = history.tail(15)[display_cols].copy()
    if TARGET in show_df.columns:
        show_df[TARGET] = show_df[TARGET].map({0: "On time", 1: "DELAYED"})
    if "route_type" in show_df.columns:
        show_df["route_type"] = show_df["route_type"].apply(_route_badge)
    st.dataframe(show_df, use_container_width=True, hide_index=True)

    st.caption(
        "All records shown are REAL Toronto (TTC) open-data delay records (2024). "
        "No synthetic data is used anywhere in this project."
    )


if __name__ == "__main__":
    main()