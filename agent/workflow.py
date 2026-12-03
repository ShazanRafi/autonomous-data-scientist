from __future__ import annotations

from typing import Literal, Optional

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from llm import gemini_llm
from agent.planner import planner_node
from agent.preprocessing import (
    choosing_target_column,
    preprocessing_node,
    train_test_split,
)
from agent.profile import column_categorizing_node, profiler_node
from state import State

MAX_CLARIFICATION_ROUNDS = 2


class PreprocessingExecutionReview(BaseModel):
    needs_human_review: bool = Field(
        description="True only when an execution issue materially changes the planned result and cannot be safely accepted as-is."
    )
    summary: str = Field(description="Brief assessment of whether execution followed the plan.")
    issues: list[str] = Field(
        description="Only material unresolved issues evidenced by the execution diagnostics."
    )
    question: Optional[str] = Field(
        default=None,
        description="One specific decision question for the human when needs_human_review is true.",
    )


def _preprocessing_execution_diagnostics(state: State) -> dict:
    report_keys = (
        "skipped_cleaning_steps",
        "drop_skipped",
        "skipped_imputation",
        "skipped_categorical_encoding",
        "skipped_scaling",
        "skipped_missing_indicator_columns",
        "skipped_group_rare_categories",
        "skipped_transform_numeric",
        "skipped_handle_outliers",
        "skipped_convert_text",
        "skipped_feature_engineering",
        "skipped_feature_selection",
    )
    return {
        key: value
        for key in report_keys
        if (value := state.get(key))
    }


def load_dataset_for_workflow(state: State) -> dict:
    dataframe = state.get("dataframe")
    if dataframe is not None:
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        return {}

    filepath = state.get("filepath")
    if not filepath:
        raise ValueError("Provide either a dataframe or a filepath.")
    return {"dataframe": pd.read_csv(filepath)}


def route_after_planning(
    state: State,
) -> Literal["clarify_plan", "clarification_limit", "choose_target"]:
    plan = state["plan"]
    if not plan.needs_clarification:
        return "choose_target"
    if state.get("clarification_rounds", 0) >= MAX_CLARIFICATION_ROUNDS:
        return "clarification_limit"
    return "clarify_plan"


def ask_for_plan_clarification(state: State) -> dict:
    plan = state["plan"]
    question = plan.clarification_question
    if not question:
        raise ValueError(
            "The plan requires clarification but does not include a clarification question."
        )

    answer = interrupt({"kind": "plan_clarification", "question": question})
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("The human clarification response must be a non-empty string.")

    return {
        "user_goal": (
            f"{state['user_goal']}\n\n"
            f"Human clarification to the planner's question "
            f"({question}): {answer.strip()}"
        ),
        "clarification_rounds": state.get("clarification_rounds", 0) + 1,
        "clarification_question": "",
    }


def clarification_limit_node(state: State) -> dict:
    return {
        "workflow_status": "awaiting_clarification",
        "clarification_question": state["plan"].clarification_question or (
            "The plan still needs clarification. Review the plan before continuing."
        ),
    }


def preprocessing_agent_node(state: State) -> dict:
    plan = state.get("plan")
    execution_report = state.get("preprocessing_node_report")
    if plan is None or execution_report is None:
        raise ValueError(
            "The preprocessing agent requires a plan and completed preprocessing output."
        )

    plan_summary = {
        "target": {
            "column": plan.target.target_column_name,
            "task_type": plan.target.task_type,
        },
        "preprocessing_steps": [
            {
                "step_number": step.step_number,
                "action": step.preprocessing_action,
                "columns": step.columns_affected,
                "method": step.method,
                "model_family": step.applies_to_model_family,
            }
            for step in plan.preprocessing_steps
        ],
        "feature_engineering_steps": [
            {
                "feature": step.new_feature_name,
                "type": step.feature_type,
                "sources": step.source_columns,
            }
            for step in plan.feature_engineering_steps
        ],
        "feature_selection": {
            "method": plan.feature_selection.selection_method,
            "pre_filters": plan.feature_selection.pre_filters,
            "must_run_inside_cross_validation": (
                plan.feature_selection.must_run_inside_cross_validation
            ),
        },
    }
    diagnostics = _preprocessing_execution_diagnostics(state)
    prompt = [
        SystemMessage(
            content=(
                """
                You are the execution-review component of a preprocessing agent. 
                Compare the planner's intended preprocessing with the executor's reports. 
                Do not change the plan or propose code. Treat expected outcomes such as 
                'no missing values', model-family steps not applying, no detected outliers, 
                and feature selection deferred to cross-validation as non-blocking. 
                Ask for human review only when a reported skip or mismatch materially 
                prevents a planned transformation or makes the resulting features unsafe 
                or materially different. Use only the supplied plan and reports; do not 
                infer missing facts. If review is needed, ask one focused question.
                """
            )
        ),
        HumanMessage(
            content=(
                f"PLANNER PLAN:\n{plan_summary}\n\n"
                f"EXECUTION SUMMARY:\n{execution_report}\n\n"
                f"SKIPPED OR DEFERRED OPERATIONS:\n{diagnostics}"
            )
        ),
    ]
    reviewer = gemini_llm.with_structured_output(PreprocessingExecutionReview)
    review = reviewer.invoke(prompt)

    if review.needs_human_review and not review.question:
        raise ValueError(
            "The execution reviewer requested human review without providing a question."
        )

    return {
        "preprocessing_agent_review": {
            "needs_human_review": review.needs_human_review,
            "summary": review.summary,
            "issues": review.issues,
            "question": review.question,
            "diagnostics": diagnostics,
        },
        "workflow_status": (
            "preprocessing_review_required"
            if review.needs_human_review
            else "preprocessing_complete"
        ),
    }


def ask_for_preprocessing_decision(state: State) -> dict:
    review = state.get("preprocessing_agent_review")
    if not review or not review.get("needs_human_review"):
        raise ValueError("A preprocessing review decision was requested without an issue.")

    answer = interrupt({
        "kind": "preprocessing_execution_review",
        "summary": review["summary"],
        "issues": review["issues"],
        "question": review["question"],
        "options": [
            {
                "decision": "continue_with_warnings",
                "description": "Accept the current output and continue, knowing the listed operations were skipped.",
            },
            {
                "decision": "stop_for_plan_revision",
                "description": "Stop here so the plan can be reviewed before continuing.",
            },
        ],
    })
    if isinstance(answer, dict):
        decision = answer.get("decision")
    elif isinstance(answer, str):
        decision = answer.strip().casefold()
        decision = {
            "continue": "continue_with_warnings",
            "stop": "stop_for_plan_revision",
        }.get(decision, decision)
    else:
        decision = None

    allowed_decisions = {
        "continue_with_warnings",
        "stop_for_plan_revision",
    }
    if decision not in allowed_decisions:
        raise ValueError(
            "Choose 'continue_with_warnings' or 'stop_for_plan_revision' "
            "when responding to preprocessing review."
        )

    return {
        "preprocessing_human_decision": decision,
        "workflow_status": (
            "preprocessing_complete_with_warnings"
            if decision == "continue_with_warnings"
            else "preprocessing_stopped_for_plan_revision"
        ),
    }


def route_after_preprocessing_review(
    state: State,
) -> Literal["ask_human", "complete", "stop"]:
    if state.get("workflow_status") == "preprocessing_review_required":
        return "ask_human"
    return "complete"


def route_after_preprocessing_decision(
    state: State,
) -> Literal["complete", "stop"]:
    if state.get("workflow_status") == "preprocessing_complete_with_warnings":
        return "complete"
    return "stop"


def preprocessing_complete_node(state: State) -> dict:
    return {
        "workflow_status": state.get("workflow_status", "preprocessing_complete")
    }


def build_workflow():
    graph = StateGraph(State)
    graph.add_node("load_dataset", load_dataset_for_workflow)
    graph.add_node("categorize_columns", column_categorizing_node)
    graph.add_node("profile_data", profiler_node)
    graph.add_node("plan", planner_node)
    graph.add_node("ask_for_clarification", ask_for_plan_clarification)
    graph.add_node("clarification_limit", clarification_limit_node)
    graph.add_node("choose_target", choosing_target_column)
    graph.add_node("split_data", train_test_split)
    graph.add_node("preprocess", preprocessing_node)
    graph.add_node("preprocessing_agent", preprocessing_agent_node)
    graph.add_node("ask_preprocessing_decision", ask_for_preprocessing_decision)
    graph.add_node("complete", preprocessing_complete_node)

    graph.add_edge(START, "load_dataset")
    graph.add_edge("load_dataset", "categorize_columns")
    graph.add_edge("categorize_columns", "profile_data")
    graph.add_edge("profile_data", "plan")
    graph.add_conditional_edges(
        "plan",
        route_after_planning,
        {
            "clarify_plan": "ask_for_clarification",
            "clarification_limit": "clarification_limit",
            "choose_target": "choose_target",
        },
    )
    graph.add_edge("ask_for_clarification", "plan")
    graph.add_edge("clarification_limit", END)
    graph.add_edge("choose_target", "split_data")
    graph.add_edge("split_data", "preprocess")
    graph.add_edge("preprocess", "preprocessing_agent")
    graph.add_conditional_edges(
        "preprocessing_agent",
        route_after_preprocessing_review,
        {
            "ask_human": "ask_preprocessing_decision",
            "complete": "complete",
        },
    )
    graph.add_conditional_edges(
        "ask_preprocessing_decision",
        route_after_preprocessing_decision,
        {
            "complete": "complete",
            "stop": END,
        },
    )
    graph.add_edge("complete", END)

    return graph.compile(checkpointer=MemorySaver())
