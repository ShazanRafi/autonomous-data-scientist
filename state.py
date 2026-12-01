from typing import TypedDict, List
import pandas as pd
from langchain_core.documents import Document
from agent.planner import Plan

class State(TypedDict):
    filepath: str
    dataframe: pd.DataFrame
    data_profile: dict
    user_goal: str
    plan: Plan
    selected_model: list[str]
    should_scale: bool
    scaling_report: dict
    target_column = str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.DataFrame
    y_test: pd.DataFrame
    scaler_plan: dict
    scaler_reasoning: dict
    llm_registry_profile: dict
    column_registry: dict
    missing_report: dict
    imputer_plan: dict
    imputer_reasoning: dict
    encoding_plan: dict
    encoding_reasoning: dict
    cleaning_report: dict
    added_missing_indicator_columns: List[dict]
    skipped_missing_indicator_columns: dict
    rare_category_map: dict
    grouped_rare_category_columns: List[dict]
    skipped_grouped_rare_category_columns: dict
    input_columns_after_dropping: List[str]
    dropped_columns: dict
    drop_skipped: list[dict]
    numeric_transformer_map: dict
    transformed_numeric_report: List[dict]
    skipped_transformed_numeric: dict
    outlier_bounds_map: dict
    handled_outliers_report: List[dict]
    skipped_handle_outliers: dict
    text_vectorizer_map: dict
    vectorized_text_report: List[dict]
    skipped_converted_text: dict
    engineered_feature_map: dict
    engineered_features_report: List[dict]
    skipped_feature_engineering: dict
    feature_selection_map: dict
    feature_selection_report: List[dict]
    skipped_feature_selection: dict

    
