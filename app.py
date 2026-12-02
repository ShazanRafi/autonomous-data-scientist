from __future__ import annotations

import json
import uuid
from typing import Any

import pandas as pd
import streamlit as st

from agent.workflow import build_workflow


st.set_page_config(
    page_title="DS Copilot | Autonomous Data Science",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
    :root {
      --ink: #182230; --muted: #6e7b8b; --line: #e8edf3;
      --blue: #3d63dd; --blue-pale: #eef3ff; --green: #2b9d78;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
    .stApp { background: #f6f8fb; }
    [data-testid="stHeader"] { background: rgba(246,248,251,.9); }
    [data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--ink); }
    h1 { font-size: 1.8rem !important; letter-spacing: -.04em; }
    h2 { font-size: 1.35rem !important; }
    .brand { display:flex; align-items:center; gap:11px; margin:0 0 2.2rem .15rem; font:800 17px 'Manrope',sans-serif; }
    .brand-mark { width:35px; height:35px; display:grid; place-items:center; border-radius:11px; color:white; background:#3d63dd; box-shadow:0 7px 17px #3d63dd38; }
    .eyebrow { color:#8e99a8; font-size:10px; font-weight:800; letter-spacing:1.5px; margin-bottom:5px; }
    .hero { background:#fff; border:1px solid var(--line); border-radius:16px; padding:25px 28px 20px; box-shadow:0 8px 32px #24304208; margin:0 0 18px; }
    .hero-sub { color:var(--muted); font-size:14px; margin-top:-8px; }
    .section-card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:20px; box-shadow:0 6px 25px #24304206; }
    .stButton > button[kind="primary"] { background:#3d63dd; border-color:#3d63dd; border-radius:9px; font-weight:700; min-height:42px; }
    .stButton > button[kind="primary"]:hover { background:#3153c4; border-color:#3153c4; }
    .stDownloadButton > button, .stButton > button[kind="secondary"] { border-radius:9px; font-weight:650; }
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:12px; padding:15px 17px; box-shadow:0 5px 22px #24304206; }
    [data-testid="stMetricLabel"] { color:var(--muted); }
    [data-testid="stMetricValue"] { font-family:'Manrope',sans-serif; }
    [data-testid="stFileUploader"] section { background:#fbfcfe; border:1px dashed #cfd8e6; border-radius:12px; }
    .stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { padding:10px 15px; }
    div[data-testid="stAlert"] { border-radius:10px; }
    .status-pill { display:inline-block; padding:5px 10px; border-radius:20px; background:#eaf8f2; color:#2b9d78; font-size:11px; font-weight:800; }
    footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


def json_safe(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return json_safe(value.model_dump())
    if isinstance(value, pd.DataFrame):
        return value.head(8).fillna("").astype(str).to_dict(orient="records")
    if isinstance(value, pd.Series):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def get_interrupt(result: Any) -> dict | None:
    if not isinstance(result, dict):
        return None
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    value = getattr(interrupts[0], "value", interrupts[0])
    return json_safe(value)


def current_workflow_state() -> dict:
    workflow = st.session_state.get("workflow")
    config = st.session_state.get("workflow_config")
    if workflow is None or config is None:
        return {}
    return workflow.get_state(config).values or {}


def execute_workflow(input_value: Any) -> None:
    workflow = st.session_state.workflow
    config = st.session_state.workflow_config
    try:
        with st.spinner("The agent is profiling your data and planning the analysis..."):
            result = workflow.invoke(input_value, config=config)
        st.session_state.pending_interrupt = get_interrupt(result)
        st.session_state.analysis_error = None
    except Exception as exc:
        st.session_state.pending_interrupt = None
        st.session_state.analysis_error = str(exc)


def start_analysis(dataframe: pd.DataFrame, goal: str, filename: str) -> None:
    workflow = build_workflow()
    thread_id = uuid.uuid4().hex
    st.session_state.workflow = workflow
    st.session_state.workflow_config = {"configurable": {"thread_id": thread_id}}
    st.session_state.dataframe = dataframe
    st.session_state.dataset_name = filename
    st.session_state.user_goal = goal
    st.session_state.analysis_error = None
    st.session_state.pending_interrupt = None
    initial_state = {
        "dataframe": dataframe,
        "filepath": filename,
        "user_goal": goal,
        "target_column": "",
        "clarification_rounds": 0,
    }
    execute_workflow(initial_state)


def render_plan(plan: Any) -> None:
    plan_data = json_safe(plan)
    if not isinstance(plan_data, dict):
        st.info("The planner has not produced a plan yet.")
        return

    target = plan_data.get("target") or {}
    first, second = st.columns(2)
    with first:
        st.markdown("#### Prediction target")
        st.write(f"**Column:** {target.get('target_column_name', 'Not selected')}")
        st.write(f"**Problem type:** {target.get('task_type', 'Not determined').replace('_', ' ').title()}")
        if target.get("why_this_target"):
            st.caption(target["why_this_target"])
    with second:
        split = plan_data.get("data_split") or {}
        st.markdown("#### Data split")
        st.write(f"**Strategy:** {split.get('split_type', 'Not specified').replace('_', ' ').title()}")
        fraction = split.get("test_fraction")
        st.write(f"**Test data:** {fraction:.0%}" if isinstance(fraction, (int, float)) else "**Test data:** Not specified")
        st.write(f"**Cross-validation folds:** {split.get('number_of_cv_folds', '—')}")

    st.markdown("#### Planned steps")
    st.write(
        f"**{len(plan_data.get('cleaning_steps') or [])}** cleaning · "
        f"**{len(plan_data.get('preprocessing_steps') or [])}** preprocessing · "
        f"**{len(plan_data.get('feature_engineering_steps') or [])}** feature engineering"
    )
    with st.expander("Full plan details"):
        st.json(plan_data)


def render_results(state: dict) -> None:
    profile = state.get("data_profile") or {}
    dataframe = st.session_state.get("dataframe")
    if not profile and dataframe is not None:
        profile = {"no_of_rows": len(dataframe), "no_of_columns": len(dataframe.columns)}

    rows = profile.get("no_of_rows")
    columns = profile.get("no_of_columns")
    missing = profile.get("total_missing_values_per_column") or {}
    missing_total = sum(int(value or 0) for value in missing.values())
    train_rows = getattr(state.get("X_train"), "shape", (None,))[0]
    test_rows = getattr(state.get("X_test"), "shape", (None,))[0]

    st.markdown('<div class="eyebrow">ANALYSIS RESULTS</div>', unsafe_allow_html=True)
    title_col, status_col = st.columns([4, 1])
    with title_col:
        st.markdown("## Your data insights")
        st.caption(
            f"{st.session_state.get('dataset_name', 'Dataset')} · "
            f"{st.session_state.get('user_goal', '')}"
        )
    with status_col:
        status = state.get("workflow_status", "in_progress").replace("_", " ").title()
        st.markdown(f'<span class="status-pill">{status}</span>', unsafe_allow_html=True)

    metrics = st.columns(4)
    metrics[0].metric("Rows", f"{rows:,}" if isinstance(rows, int) else "—")
    metrics[1].metric("Columns", f"{columns:,}" if isinstance(columns, int) else "—")
    metrics[2].metric("Missing values", f"{missing_total:,}")
    metrics[3].metric("Train / test rows", f"{train_rows:,} / {test_rows:,}" if train_rows is not None and test_rows is not None else "—")

    tabs = st.tabs(["Overview", "Model plan", "Preprocessing", "Data preview"])
    with tabs[0]:
        left, right = st.columns([1.2, 1])
        with left:
            st.markdown("### Dataset profile")
            st.write(f"**Target:** {state.get('target_column') or 'Pending planner decision'}")
            st.write(f"**Task:** {str(state.get('task_type') or 'Not determined').replace('_', ' ').title()}")
            st.write(f"**Duplicate rows:** {profile.get('total_no_of duplicated_rows', '—')}")
            constants = profile.get("constant_columns") or []
            st.write(f"**Constant columns:** {', '.join(map(str, constants)) if constants else 'None detected'}")
        with right:
            st.markdown("### Missing values by column")
            if missing:
                missing_frame = pd.DataFrame(
                    [{"Column": str(name), "Missing": int(count or 0)} for name, count in missing.items()]
                )
                st.dataframe(missing_frame, hide_index=True, use_container_width=True)
            else:
                st.info("The profile is still being prepared.")
        if state.get("column_registry"):
            with st.expander("Column roles and types"):
                registry = state["column_registry"]
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Column": name,
                            "Type": details.get("semantic_type"),
                            "Role": details.get("role"),
                            "Encoding": details.get("suggested_encoding"),
                            "Confidence": details.get("confidence"),
                        }
                        for name, details in registry.items()
                    ]),
                    hide_index=True,
                    use_container_width=True,
                )
    with tabs[1]:
        render_plan(state.get("plan"))
    with tabs[2]:
        review = state.get("preprocessing_agent_review") or {}
        if review:
            st.markdown("### Execution review")
            st.write(review.get("summary", ""))
            for issue in review.get("issues") or []:
                st.warning(issue)
        report = state.get("preprocessing_node_report")
        if report:
            st.markdown("### Preprocessing report")
            st.json(json_safe(report))
        else:
            st.info("Preprocessing details will appear here as the workflow progresses.")
        if state.get("split_report"):
            with st.expander("Train/test split details"):
                st.json(json_safe(state["split_report"]))
    with tabs[3]:
        if dataframe is not None:
            st.dataframe(dataframe.head(100), use_container_width=True, height=360)
            st.caption(f"Showing up to 100 of {len(dataframe):,} rows.")
        else:
            st.info("No dataset preview is available.")


def render_interrupt(interrupt: dict) -> None:
    kind = interrupt.get("kind")
    st.markdown("### A quick decision is needed")
    if kind == "plan_clarification":
        st.info(interrupt.get("question", "Please clarify the analysis goal."))
        with st.form("clarification_form"):
            answer = st.text_area("Your response", placeholder="Add the details the agent needs...")
            submitted = st.form_submit_button("Continue analysis", type="primary")
        if submitted:
            if not answer.strip():
                st.error("Please enter a response before continuing.")
            else:
                execute_workflow(answer.strip())
                st.rerun()
    elif kind == "preprocessing_execution_review":
        st.write(interrupt.get("summary", "The execution differs from the original plan."))
        for issue in interrupt.get("issues") or []:
            st.warning(issue)
        st.write(interrupt.get("question", "How would you like to proceed?"))
        continue_col, stop_col = st.columns(2)
        with continue_col:
            if st.button("Continue with warnings", type="primary", use_container_width=True):
                execute_workflow({"decision": "continue_with_warnings"})
                st.rerun()
        with stop_col:
            if st.button("Stop for plan revision", use_container_width=True):
                execute_workflow({"decision": "stop_for_plan_revision"})
                st.rerun()
    else:
        st.warning(json.dumps(json_safe(interrupt), indent=2))


with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">▥</div><span>DS Copilot</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("##### WORKSPACE")
    st.caption("✦  Autonomous analysis")
    st.markdown("---")
    st.markdown("##### AGENT STATUS")
    st.success("Agent ready")
    st.caption("Gemini · LangGraph workflow")
    st.markdown("---")
    st.caption("Upload a CSV and describe the question you want your data to answer.")

st.markdown('<div class="eyebrow">AUTONOMOUS WORKSPACE</div>', unsafe_allow_html=True)
st.title("Data Science Agent")
st.markdown(
    '<div class="hero"><h3 style="margin:0 0 5px">Turn your data into decisions</h3>'
    '<div class="hero-sub">Upload a dataset and let your agent profile, plan, and prepare the analysis.</div></div>',
    unsafe_allow_html=True,
)

if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None
if "analysis_error" not in st.session_state:
    st.session_state.analysis_error = None

with st.container(border=True):
    st.markdown("### Start a new analysis")
    st.caption("Upload a CSV, then tell the agent what you want to understand.")
    uploaded_file = st.file_uploader("Dataset (CSV)", type=["csv"], help="Upload a CSV file up to 100 MB.")
    goal = st.text_area(
        "What would you like to analyze?",
        value=st.session_state.get("goal_input", ""),
        placeholder="Example: Predict customer churn and identify the strongest risk factors...",
        height=100,
        key="goal_input",
    )
    run_col, help_col = st.columns([1, 3])
    with run_col:
        run_clicked = st.button("Run analysis  →", type="primary", use_container_width=True)
    with help_col:
        st.caption("Your file is processed locally by this app and is not retained as a saved upload.")

if run_clicked:
    if uploaded_file is None:
        st.error("Please upload a CSV dataset.")
    elif not goal.strip():
        st.error("Describe the analysis goal.")
    else:
        try:
            dataframe = pd.read_csv(uploaded_file)
            if dataframe.empty:
                st.error("The uploaded dataset is empty.")
            else:
                start_analysis(dataframe, goal.strip(), uploaded_file.name)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            st.error(f"Could not read the CSV: {exc}")

if st.session_state.analysis_error:
    st.error(f"Analysis failed: {st.session_state.analysis_error}")

if st.session_state.pending_interrupt:
    render_interrupt(st.session_state.pending_interrupt)

if st.session_state.get("workflow") is not None:
    render_results(current_workflow_state())

if st.button("Start a fresh analysis", type="secondary"):
    for key in ("workflow", "workflow_config", "dataframe", "dataset_name", "user_goal", "pending_interrupt", "analysis_error"):
        st.session_state.pop(key, None)
    st.rerun()
