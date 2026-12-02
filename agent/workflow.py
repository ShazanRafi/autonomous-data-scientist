from __future__ import annotations

from typing import Literal

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agent.planner import planner_node
from agent.preprocessing import (
    choosing_target_column,
    preprocessing_node,
    train_test_split,
)
from agent.profile import column_categorizing_node, profiler_node
from state import State

MAX_CLARIFICATION_ROUNDS = 2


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


def preprocessing_complete_node(state: State) -> dict:
    return {"workflow_status": "preprocessing_complete"}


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
    graph.add_edge("preprocess", "complete")
    graph.add_edge("complete", END)

    return graph.compile(checkpointer=MemorySaver())
