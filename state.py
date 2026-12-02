from __future__ import annotations

from typing import Any, List, Literal, TypedDict
import pandas as pd

class State(TypedDict):
    filepath: str
    dataframe: pd.DataFrame
    data_profile: dict
    user_goal: str
    plan: Any
    selected_model: str
    scaling_report: List[dict]
    target_column: str
    task_type: Literal["binary_classification", "multiclass_classification", "regression"]
    workflow_status: Literal[
        "awaiting_clarification",
        "preprocessing_review_required",
        "preprocessing_complete",
        "preprocessing_complete_with_warnings",
        "preprocessing_stopped_for_plan_revision",
    ]
    clarification_question: str
    clarification_rounds: int
    preprocessing_agent_review: dict
    preprocessing_human_decision: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    split_report: dict
    target_label_mapping: dict[object, int]
    target_classes: list[object]
    llm_registry_profile: dict
    column_registry: dict
    missing_report: dict
    imputation_map: dict
    imputation_report: List[dict]
    skipped_imputation: dict
    encoding_map: dict
    categorical_encoding_report: List[dict]
    skipped_categorical_encoding: dict
    scaler_map: dict
    skipped_scaling: dict
    cleaning_reports: List[dict]
    skipped_cleaning_steps: dict
    added_missing_indicator_columns: List[dict]
    skipped_missing_indicator_columns: dict
    rare_category_map: dict
    grouped_rare_categories_report: List[dict]
    skipped_group_rare_categories: dict
    skipped_grouped_rare_category_columns: dict
    input_columns_after_dropping: List[str]
    dropped_columns: dict
    drop_skipped: list[dict]
    numeric_transform_map: dict
    transformed_numeric_report: List[dict]
    skipped_transform_numeric: dict
    outlier_bounds_map: dict
    handled_outliers_report: List[dict]
    skipped_handle_outliers: dict
    text_vectorizer_map: dict
    vectorized_text_report: List[dict]
    skipped_convert_text: dict
    engineered_feature_map: dict
    engineered_features_report: List[dict]
    skipped_feature_engineering: dict
    feature_selection_map: dict
    feature_selection_report: List[dict]
    skipped_feature_selection: dict
    preprocessing_node_report: dict

    
