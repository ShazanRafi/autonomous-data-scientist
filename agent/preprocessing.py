from agent.planner import cleaning_step_to_function_kwargs
from llm import gemini_llm
from sklearn.model_selection import GroupShuffleSplit, train_test_split as sklearn_train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from registry import MODEL_REGISTRY
from helping_function import percentage_of_outliers, compute_outlier_bounds
from data_cleaning_functions import *
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, MaxAbsScaler, PowerTransformer, QuantileTransformer
from state import State
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
import math
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import RFE, mutual_info_classif, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LogisticRegression

def choosing_target_column(state: State) ->dict:
    plan = state.get("plan")
    if plan is None:
        raise ValueError("A modeling plan is required to choose the target column.")

    dataframe = state.get("dataframe")
    if dataframe is None:
        raise ValueError("A dataframe is required to validate the target column.")

    target_column = plan.target.target_column_name
    if target_column not in dataframe.columns:
        raise ValueError(
            f"Target column '{target_column}' from the plan was not found in the dataframe."
        )

    return {
        "target_column": target_column,
        "task_type": plan.target.task_type,
    }

def train_test_split(state: State)-> dict:
    plan = state.get("plan")
    if plan is None:
        raise ValueError("A modeling plan is required to split the data.")

    df = state.get("dataframe")
    if not isinstance(df, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    target = state.get("target_column") or plan.target.target_column_name
    if target not in df.columns:
        raise ValueError(f"Target column {target!r} was not found in dataframe.")

    split_plan = plan.data_split
    split_type = split_plan.split_type
    test_fraction = split_plan.test_fraction
    if not 0 < test_fraction < 1:
        raise ValueError(
            f"data_split.test_fraction must be between 0 and 1, got {test_fraction!r}."
        )

    n_input = len(df)
    usable_df = df.loc[df[target].notna()].copy()
    dropped_missing_target = n_input - len(usable_df)
    if len(usable_df) < 2:
        raise ValueError("At least two rows with a non-missing target are required to split.")

    y = usable_df[target]
    X = usable_df.drop(columns=[target])
    n_test = math.ceil(test_fraction * len(usable_df))
    n_train = len(usable_df) - n_test
    if n_train < 1 or n_test < 1:
        raise ValueError(
            f"test_fraction={test_fraction} leaves an empty train or test split "
            f"for {len(usable_df)} usable rows."
        )

    report = {
        "split_type": split_type,
        "test_fraction_requested": test_fraction,
        "rows_before_split": n_input,
        "rows_missing_target_dropped": dropped_missing_target,
        "rows_train": n_train,
        "rows_test": n_test,
        "special_column_name": split_plan.special_column_name,
    }

    if split_type == "random":
        X_train, X_test, y_train, y_test = sklearn_train_test_split(
            X, y, test_size=test_fraction, random_state=42
        )

    elif split_type == "stratified":
        task_type = state.get("task_type") or plan.target.task_type
        if task_type == "regression":
            raise ValueError("A stratified split is only supported for classification targets.")
        class_counts = y.value_counts()
        n_classes = len(class_counts)
        if n_classes < 2 or class_counts.min() < 2:
            raise ValueError(
                "A stratified split requires at least two classes and at least two "
                "rows in every class."
            )
        if n_train < n_classes or n_test < n_classes:
            raise ValueError(
                f"A stratified split of {len(y)} rows with {n_classes} classes needs "
                f"at least {n_classes} rows in each split; requested train={n_train}, "
                f"test={n_test}."
            )
        X_train, X_test, y_train, y_test = sklearn_train_test_split(
            X,
            y,
            test_size=test_fraction,
            random_state=42,
            stratify=y,
        )

    elif split_type == "group_based":
        group_column = split_plan.special_column_name
        if not group_column:
            raise ValueError("group_based splitting requires special_column_name.")
        if group_column == target or group_column not in usable_df.columns:
            raise ValueError(
                f"Group column {group_column!r} must exist in the data and differ from the target."
            )
        groups = usable_df[group_column]
        if groups.isna().any():
            raise ValueError(
                f"Group column {group_column!r} contains missing values; resolve them before splitting."
            )
        if groups.nunique() < 2:
            raise ValueError("group_based splitting requires at least two distinct groups.")

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_fraction,
            random_state=42,
        )
        train_positions, test_positions = next(splitter.split(X, y, groups=groups))
        X_train, X_test = X.iloc[train_positions], X.iloc[test_positions]
        y_train, y_test = y.iloc[train_positions], y.iloc[test_positions]
        train_groups = set(groups.iloc[train_positions].unique())
        test_groups = set(groups.iloc[test_positions].unique())
        if train_groups.intersection(test_groups):
            raise RuntimeError("Group split produced overlapping groups.")
        report["groups_train"] = len(train_groups)
        report["groups_test"] = len(test_groups)

    elif split_type == "time_based":
        time_column = split_plan.special_column_name
        if not time_column:
            raise ValueError("time_based splitting requires special_column_name.")
        if time_column == target or time_column not in usable_df.columns:
            raise ValueError(
                f"Time column {time_column!r} must exist in the data and differ from the target."
            )

        time_values = usable_df[time_column]
        if time_values.isna().any():
            raise ValueError(
                f"Time column {time_column!r} contains missing values; resolve them before splitting."
            )
        if not (
            pd.api.types.is_numeric_dtype(time_values)
            or pd.api.types.is_datetime64_any_dtype(time_values)
        ):
            parsed_times = pd.to_datetime(time_values, errors="coerce", format="mixed")
            if parsed_times.isna().any():
                raise ValueError(
                    f"Time column {time_column!r} must contain sortable numeric or datetime values."
                )
            time_values = parsed_times

        order = time_values.reset_index(drop=True).sort_values(kind="mergesort").index.to_numpy()
        split_position = n_train
        sorted_times = time_values.iloc[order].reset_index(drop=True)
        while (
            0 < split_position < len(sorted_times)
            and sorted_times.iloc[split_position] == sorted_times.iloc[split_position - 1]
        ):
            split_position -= 1
        if split_position < 1 or split_position >= len(sorted_times):
            raise ValueError(
                "time_based splitting cannot create non-empty train and test sets "
                "without dividing identical timestamps across the boundary."
            )

        train_positions, test_positions = order[:split_position], order[split_position:]
        X_train, X_test = X.iloc[train_positions], X.iloc[test_positions]
        y_train, y_test = y.iloc[train_positions], y.iloc[test_positions]
        report["time_column"] = time_column
        report["time_train_end"] = str(sorted_times.iloc[split_position - 1])
        report["time_test_start"] = str(sorted_times.iloc[split_position])
        report["rows_train"] = len(train_positions)
        report["rows_test"] = len(test_positions)

    else:
        raise ValueError(f"Unsupported data split type: {split_type!r}.")

    report["rows_train"] = len(X_train)
    report["rows_test"] = len(X_test)
    report["test_fraction_actual"] = len(X_test) / len(usable_df)
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'split_report': report,
    }

def select_model(state: State)-> dict:
    plan = state.get("plan")
    if plan is None:
        raise ValueError("A modeling plan is required to select the primary model.")

    primary_models = [
        model for model in plan.candidate_models
        if model.role_in_comparison == "primary"
    ]
    if len(primary_models) != 1:
        raise ValueError(
            f"The modeling plan must contain exactly one primary model; found {len(primary_models)}."
        )

    return {"selected_model": primary_models[0].model_name}
#********************************************************************REMOVING USELESS COLUMNS*******************************************************************

def drop_columns(state: State) -> dict:

    plan = state["plan"]
    decisions = plan.columns_to_drop

    target_name = state.get("target_column")
    X_train = state["X_train"].copy()
    X_test = state["X_test"].copy()

    skipped = []
    drop_log = {}

    for d in decisions:
        col = d.column_name

        if col not in X_train.columns or col not in X_test.columns:
            skipped.append({"column": col, "reason": "not present in both train and test data"})
            continue
        if col == target_name:
            skipped.append({"column": col, "reason": "refused: this is the target column"})
            continue
        if col in drop_log:
            continue 

        drop_log[col] = {
            "drop_reason": d.drop_reason,
            "evidence_from_profile": d.evidence_from_profile,
            "explanation": d.explanation,
        }

    input_columns = [c for c in X_train.columns if c not in drop_log]
    column_registry = _column_registry_info(state)

    return {
        "X_train": X_train[input_columns],
        "X_test": X_test[input_columns],
        "input_columns_after_dropping": input_columns,
        "column_registry": {c: i for c, i in column_registry.items() if c in input_columns},
        "dropped_columns": drop_log,
        "drop_skipped": skipped,
    }

#********************************************************************DATA CLEANING**********************************************************************


CLEANING_FUNCTIONS = {
    "replace_fake_missing_values_with_nan": replace_fake_missing_values_with_nan,
    "remove_rows_with_missing_target": remove_rows_with_missing_target,
    "remove_rows_that_are_completely_empty": remove_rows_that_are_completely_empty,
    "replace_infinite_values_with_nan": replace_infinite_values_with_nan,

    "trim_whitespace": trim_whitespace,
    "standardize_text_case": standardize_text_case,
    "fix_unicode_and_encoding_issues": fix_unicode_and_encoding_issues,
    "remove_special_characters": remove_special_characters,
    "merge_spelling_variants_of_same_category": merge_spelling_variants_of_same_category,
    "standardize_boolean_labels": standardize_boolean_labels,

    "convert_text_to_numeric": convert_text_to_numeric,
    "convert_percentage_text_to_number": convert_percentage_text_to_number,
    "convert_text_to_datetime": convert_text_to_datetime,
    "convert_numeric_codes_to_categorical": convert_numeric_codes_to_categorical,
    "convert_to_correct_dtype": convert_to_correct_dtype,
    "split_combined_column_into_parts": split_combined_column_into_parts,

    "convert_units_to_common_unit": convert_units_to_common_unit,
    "fix_impossible_values": fix_impossible_values,
    "fix_wrong_sign_values": fix_wrong_sign_values,
    "cap_physically_impossible_extremes": cap_physically_impossible_extremes,

    "remove_exact_duplicate_rows": remove_exact_duplicate_rows,
    "remove_duplicate_rows_by_key_columns": remove_duplicate_rows_by_key_columns,
}


def data_cleaning(state: State) -> dict:
    X_train = state["X_train"].copy()
    X_test = state["X_test"].copy()
    y_train = state["y_train"].copy()
    y_test = state["y_test"].copy()

    cleaning_reports = []
    skipped = {}

    unsupported_config_actions = {
        "convert_units_to_common_unit",
        "fix_impossible_values",
        "cap_physically_impossible_extremes",
    }
    row_actions = {
        "remove_rows_with_missing_target",
        "remove_rows_that_are_completely_empty",
    }

    for step in sorted(state["plan"].cleaning_steps, key=lambda item: item.step_number):
        action = step.cleaning_action
        if action in unsupported_config_actions:
            skipped[action] = (
                "the cleaning-step schema does not provide the structured parameters "
                "required to execute this action"
            )
            continue

        if action in {"convert_to_correct_dtype", "convert_numeric_codes_to_categorical"} and not step.column_semantic_types:
            skipped[action] = "column_semantic_types are required by the cleaning-step schema"
            continue
        if action == "split_combined_column_into_parts" and not step.split_rules:
            skipped[action] = "split_rules are required by the cleaning-step schema"
            continue

        kwargs = cleaning_step_to_function_kwargs(step)
        cleaning_function = CLEANING_FUNCTIONS[action]

        if action in row_actions:
            X_train, y_train = cleaning_function(X_train, y_train, **kwargs)
            X_test, y_test = cleaning_function(X_test, y_test, **kwargs)

        elif action == "remove_exact_duplicate_rows":
            split_reports = {}
            for split_name, X, y in (
                ("train", X_train, y_train),
                ("test", X_test, y_test),
            ):
                target_name = y.name or "__target__"
                while target_name in X.columns:
                    target_name += "_"
                complete_rows = pd.concat([X, y.rename(target_name)], axis=1)
                keep = ~complete_rows.duplicated(keep="first")
                split_reports[split_name] = {
                    "rows_before": len(X),
                    "rows_after": int(keep.sum()),
                    "duplicates_removed": int((~keep).sum()),
                }
                if split_name == "train":
                    X_train, y_train = X.loc[keep], y.loc[keep]
                else:
                    X_test, y_test = X.loc[keep], y.loc[keep]
            cleaning_reports.append({"action": action, **split_reports})

        elif action == "remove_duplicate_rows_by_key_columns":
            key_columns = step.columns_affected
            missing_columns = [
                col for col in key_columns
                if col not in X_train.columns or col not in X_test.columns
            ]
            if not key_columns or missing_columns:
                skipped[action] = (
                    "key columns are missing or unavailable: "
                    f"keys={key_columns!r}, missing={missing_columns!r}"
                )
                continue

            split_reports = {}
            for split_name, X, y in (
                ("train", X_train, y_train),
                ("test", X_test, y_test),
            ):
                keep = ~X.duplicated(subset=key_columns, keep="first")
                removed = int((~keep).sum())
                split_reports[split_name] = {
                    "rows_before": len(X),
                    "rows_after": int(keep.sum()),
                    "duplicates_removed": removed,
                    "duplicate_percentage": round(100 * removed / len(X), 2) if len(X) else 0,
                }
                if split_name == "train":
                    X_train, y_train = X.loc[keep], y.loc[keep]
                else:
                    X_test, y_test = X.loc[keep], y.loc[keep]
            cleaning_reports.append({"action": action, **split_reports})

        elif action == "fix_wrong_sign_values":
            if not step.columns_affected:
                skipped[action] = "columns_affected is required to identify values to correct"
                continue
            X_train = cleaning_function(X_train, non_negative_columns=step.columns_affected)
            X_test = cleaning_function(X_test, non_negative_columns=step.columns_affected)

        elif action == "merge_spelling_variants_of_same_category":
            columns = step.columns_affected
            if not columns:
                skipped[action] = "columns_affected is required to identify categories to normalize"
                continue
            missing_columns = [
                col for col in columns
                if col not in X_train.columns or col not in X_test.columns
            ]
            if missing_columns:
                skipped[action] = f"columns are not present in both splits: {missing_columns}"
                continue
            train_original = X_train[columns].copy()
            cleaned_train = cleaning_function(train_original, **kwargs)
            for col in columns:
                mapping = (
                    pd.DataFrame({"original": train_original[col], "cleaned": cleaned_train[col]})
                    .dropna(subset=["original"])
                    .drop_duplicates(subset=["original"])
                    .set_index("original")["cleaned"]
                    .to_dict()
                )
                X_test[col] = X_test[col].replace(mapping)
                X_train[col] = cleaned_train[col]

        else:
            columns = step.columns_affected
            if not columns:
                skipped[action] = "columns_affected is required for this column-level action"
                continue
            missing_columns = [
                col for col in columns
                if col not in X_train.columns or col not in X_test.columns
            ]
            if missing_columns:
                skipped[action] = f"columns are not present in both splits: {missing_columns}"
                continue

            def apply_to_columns(frame: pd.DataFrame) -> pd.DataFrame:
                if action == "split_combined_column_into_parts":
                    return cleaning_function(frame, **kwargs)
                transformed = cleaning_function(frame[columns].copy(), **kwargs)
                frame = frame.copy()
                for col in transformed.columns:
                    frame[col] = transformed[col]
                return frame

            X_train = apply_to_columns(X_train)
            X_test = apply_to_columns(X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "cleaning_reports": cleaning_reports,
        "skipped_cleaning_steps": skipped,
    }


#**********************************************************************IMPUTATION********************************************************************

def _column_registry_info(state: State) -> dict:
    registry = state.get("column_registry")
    if registry is None:
        return {}
    if isinstance(registry, dict):
        return {
            name: info.model_dump() if hasattr(info, "model_dump") else info
            for name, info in registry.items()
        }

    columns = getattr(registry, "columns", None)
    if columns is None:
        raise TypeError("column_registry must be a mapping or a ColumnRegistry.")
    return {
        column.name: column.model_dump() if hasattr(column, "model_dump") else vars(column)
        for column in columns
    }


def _preprocessing_steps(state: State) -> list:
    plan = state.get("plan")
    return sorted(plan.preprocessing_steps, key=lambda step: step.step_number) if plan else []


def _step_applies_to_selected_model(step, state: State) -> bool:
    scope = step.applies_to_model_family
    if scope == "all_models":
        return True

    model_name = state.get("selected_model")
    if not model_name:
        raise ValueError(f"selected_model is required for a {scope} preprocessing step.")
    model_info = MODEL_REGISTRY.get(model_name)
    if model_info is None:
        raise ValueError(f"Unknown selected model: {model_name!r}")

    family = model_info["family"]
    if scope == "linear_and_distance_based_models":
        return family in {"linear", "distance", "kernel", "neural"}
    if scope == "tree_based_models":
        return family in {"tree", "bagging", "boosting"}
    raise ValueError(f"Unsupported preprocessing model family: {scope!r}")


def analyze_missing_values(state: State) -> dict:

    X_train = state["X_train"]

    column_registry = _column_registry_info(state)

    missing_report = {}

    for col in X_train.columns:
        n_missing = int(X_train[col].isnull().sum())
        if n_missing == 0:
            continue

        non_missing_values = X_train[col].dropna()
        kind = column_registry.get(col, {}).get("semantic_type", "unknown")
        info = {
            "kind": kind,
            "n_missing": n_missing,
            "missing_percentage": round(float(X_train[col].isnull().mean() * 100), 2),
            "unique_values": int(non_missing_values.nunique()),
        }
        if kind.startswith("numeric"):
            info["skewness"] = float(non_missing_values.skew()) if len(non_missing_values) > 2 else 0.0
            info["percentage_of_outlier"] = percentage_of_outliers(non_missing_values)

        missing_report[col] = info

    return {"missing_report": missing_report}

def impute_missing_values(state: State) -> dict:
    X_train = state["X_train"].copy()
    X_test = state["X_test"].copy()
    fitted_imputers: dict[str, object] = {}
    report, skipped = [], {}

    for step in _preprocessing_steps(state):
        if step.preprocessing_action != "impute_missing_values":
            continue
        if not _step_applies_to_selected_model(step, state):
            continue

        method = step.method.strip()
        normalized_method = method.casefold()
        if normalized_method in {"none", "passthrough"}:
            for col in step.columns_affected or []:
                report.append({
                    "column": col,
                    "method": "passthrough",
                    "reason": "planner selected no imputation",
                })
            continue
        if normalized_method.startswith("constant:"):
            strategy = "constant"
            fill_value = method.split(":", 1)[1].strip()
            if not fill_value:
                for col in step.columns_affected:
                    skipped[col] = "constant imputation requires a non-empty fill value"
                continue
        elif normalized_method == "constant":
            match = re.search(
                r"(?:fill_value|constant)\s*=\s*([^,]+)",
                step.method_parameters,
                flags=re.IGNORECASE,
            )
            if match is None:
                for col in step.columns_affected:
                    skipped[col] = "constant imputation requires fill_value in method_parameters"
                continue
            strategy = "constant"
            fill_value = match.group(1).strip().strip("'\"")
        else:
            strategy = {
                "mode": "most_frequent",
                "most_frequent": "most_frequent",
                "mean": "mean",
                "median": "median",
            }.get(normalized_method)
            fill_value = None
            if strategy is None:
                for col in step.columns_affected:
                    skipped[col] = f"unsupported imputation method: {method!r}"
                continue

        for col in step.columns_affected or []:
            if col in fitted_imputers or col in skipped:
                continue
            if col not in X_train.columns or col not in X_test.columns:
                skipped[col] = "column is not present in both train and test data"
                continue

            train_missing = int(X_train[col].isna().sum())
            test_missing = int(X_test[col].isna().sum())
            if train_missing + test_missing == 0:
                skipped[col] = "no missing values in train or test data"
                continue
            if X_train[col].dropna().empty:
                skipped[col] = "training column is entirely missing; no fill value can be learned"
                continue
            if strategy in {"mean", "median"} and not pd.api.types.is_numeric_dtype(X_train[col]):
                skipped[col] = f"{strategy} imputation requires a numeric column, got {X_train[col].dtype}"
                continue

            column_fill_value = fill_value
            if strategy == "constant" and pd.api.types.is_numeric_dtype(X_train[col]):
                numeric_fill_value = pd.to_numeric(column_fill_value, errors="coerce")
                if pd.isna(numeric_fill_value):
                    skipped[col] = f"numeric column requires a numeric constant, got {column_fill_value!r}"
                    continue
                column_fill_value = numeric_fill_value

            imputer = SimpleImputer(strategy=strategy, fill_value=column_fill_value)
            train_column = X_train[[col]].copy()
            test_column = X_test[[col]].copy()
            if not pd.api.types.is_numeric_dtype(X_train[col]):
                train_column[col] = train_column[col].astype(object).where(train_column[col].notna(), np.nan)
                test_column[col] = test_column[col].astype(object).where(test_column[col].notna(), np.nan)
            else:
                train_column[col] = train_column[col].astype("float64")
                test_column[col] = test_column[col].astype("float64")

            try:
                imputed_train = imputer.fit_transform(train_column).ravel()
                imputed_test = imputer.transform(test_column).ravel()
            except (TypeError, ValueError) as exc:
                skipped[col] = f"imputation failed: {exc}"
                continue

            X_train[col] = imputed_train
            X_test[col] = imputed_test
            fitted_imputers[col] = imputer
            report.append({
                "column": col,
                "method": strategy,
                "fill_value": repr(imputer.statistics_[0]),
                "train_values_filled": train_missing,
                "test_values_filled": test_missing,
            })

    return {
        "X_train": X_train,
        "X_test": X_test,
        "imputation_map": fitted_imputers,
        "imputation_report": report,
        "skipped_imputation": skipped,
    }

#*******************************************************************ENCODING*******************************************************************

def encode_categorical_columns(state: State) -> dict:
    X_train = state["X_train"].copy()
    X_test = state["X_test"].copy()
    column_registry = _column_registry_info(state)
    fitted_encoders: dict[str, dict] = {}
    report, skipped = [], {}

    for step in _preprocessing_steps(state):
        if step.preprocessing_action != "encode_categorical_column":
            continue
        if not _step_applies_to_selected_model(step, state):
            continue

        method = step.method.strip().casefold().replace("-", "_").replace(" ", "_")
        if method in {"onehot", "one_hot_encoding"}:
            method = "one_hot"
        elif method in {"ordinal_encoding"}:
            method = "ordinal"
        elif method == "frequency_encoding":
            method = "frequency"

        for col in step.columns_affected or []:
            if col in fitted_encoders or col in skipped:
                continue
            if col not in X_train.columns or col not in X_test.columns:
                skipped[col] = "column is not present in both train and test data"
                continue
            semantic_type = column_registry.get(col, {}).get("semantic_type")
            if semantic_type not in {"categorical_nominal", "categorical_ordinal", "binary"}:
                skipped[col] = f"semantic type is {semantic_type!r}, not a supported categorical type"
                continue
            if X_train[col].isna().any() or X_test[col].isna().any():
                skipped[col] = "impute missing values before categorical encoding"
                continue

            if method == "one_hot":
                categories = pd.unique(X_train[col]).tolist()
                if not categories:
                    skipped[col] = "training column has no categories"
                    continue
                output_columns = [f"{col}__onehot_{i}" for i in range(len(categories))]
                collisions = [name for name in output_columns if name in X_train.columns or name in X_test.columns]
                if collisions:
                    skipped[col] = f"one-hot output columns already exist: {collisions}"
                    continue

                def one_hot_frame(series: pd.Series) -> pd.DataFrame:
                    categorical = pd.Series(
                        pd.Categorical(series, categories=categories),
                        index=series.index,
                    )
                    encoded = pd.get_dummies(categorical, dtype=np.int8)
                    encoded.columns = output_columns
                    return encoded

                encoded_train = one_hot_frame(X_train[col])
                encoded_test = one_hot_frame(X_test[col])
                artifact = {
                    "method": method,
                    "categories": categories,
                    "feature_names": output_columns,
                }
                X_train = pd.concat([X_train.drop(columns=[col]), encoded_train], axis=1)
                X_test = pd.concat([X_test.drop(columns=[col]), encoded_test], axis=1)

            elif method == "ordinal":
                ordinal_order = column_registry.get(col, {}).get("ordinal_order")
                if not ordinal_order:
                    skipped[col] = "ordinal encoding requires an explicit ordinal_order in column_registry"
                    continue
                category_to_code = {category: code for code, category in enumerate(ordinal_order)}
                unknown_train = X_train[col].map(category_to_code).isna()
                if unknown_train.any():
                    skipped[col] = "training values are missing from the declared ordinal_order"
                    continue
                encoded_train = X_train[col].map(category_to_code).astype("int64")
                encoded_test = X_test[col].map(category_to_code).fillna(-1).astype("int64")
                artifact = {
                    "method": method,
                    "category_to_code": category_to_code,
                    "unknown_value": -1,
                }
                X_train[col] = encoded_train
                X_test[col] = encoded_test

            elif method == "frequency":
                frequency_map = X_train[col].value_counts(normalize=True).to_dict()
                if not frequency_map:
                    skipped[col] = "training column has no categories"
                    continue
                X_train[col] = X_train[col].map(frequency_map).astype("float64")
                X_test[col] = X_test[col].map(frequency_map).fillna(0.0).astype("float64")
                artifact = {
                    "method": method,
                    "frequency_map": frequency_map,
                    "unknown_value": 0.0,
                }

            elif method == "target_encoding_inside_cv":
                skipped[col] = (
                    "target encoding requires fold-aware out-of-fold fitting and is not supported "
                    "by this train/test executor"
                )
                continue
            else:
                skipped[col] = f"unsupported categorical encoding method: {step.method!r}"
                continue

            fitted_encoders[col] = artifact
            category_count = len(
                artifact.get(
                    "categories",
                    artifact.get("category_to_code", artifact.get("frequency_map", {})),
                )
            )
            report.append({
                "column": col,
                "method": method,
                "n_categories_train": category_count,
                "output_columns": artifact.get("feature_names", [col]),
            })

    return {
        "X_train": X_train,
        "X_test": X_test,
        "encoding_map": fitted_encoders,
        "categorical_encoding_report": report,
        "skipped_categorical_encoding": skipped,
    }


def encoder_for_target_column(state: State) ->dict:
    plan = state.get("plan")
    if plan is None:
        raise ValueError("A modeling plan is required to encode the target.")

    target_spec = plan.target
    y_train = state.get("y_train")
    y_test = state.get("y_test")
    if y_train is None or y_test is None:
        raise ValueError("Both y_train and y_test are required to encode the target.")

    if isinstance(y_train, pd.DataFrame):
        if y_train.shape[1] != 1:
            raise ValueError("y_train must contain exactly one target column.")
        y_train = y_train.iloc[:, 0]
    if isinstance(y_test, pd.DataFrame):
        if y_test.shape[1] != 1:
            raise ValueError("y_test must contain exactly one target column.")
        y_test = y_test.iloc[:, 0]

    if not isinstance(y_train, pd.Series) or not isinstance(y_test, pd.Series):
        raise TypeError("y_train and y_test must be pandas Series or one-column DataFrames.")

    if y_train.isna().any() or y_test.isna().any():
        raise ValueError(
            "Target labels contain missing values; remove or resolve them before encoding."
        )

    if target_spec.task_type == "regression":
        if (
            not pd.api.types.is_numeric_dtype(y_train)
            or pd.api.types.is_bool_dtype(y_train)
            or not pd.api.types.is_numeric_dtype(y_test)
            or pd.api.types.is_bool_dtype(y_test)
        ):
            raise ValueError("A regression target must be numeric in both train and test data.")

        return {
            "y_train": y_train,
            "y_test": y_test,
            "target_label_mapping": {},
            "target_classes": [],
        }

    from sklearn.preprocessing import LabelEncoder

    encoder = LabelEncoder()
    try:
        encoder.fit(y_train)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Classification target labels must have a consistent, sortable type."
        ) from exc

    classes = encoder.classes_.tolist()
    if len(classes) < 2:
        raise ValueError("Classification requires at least two classes in y_train.")

    class_to_index = {label: index for index, label in enumerate(classes)}

    if target_spec.task_type == "binary_classification":
        if len(classes) != 2:
            raise ValueError(
                f"Binary classification requires exactly two training classes; found {len(classes)}."
            )
        positive_label = target_spec.positive_class_label
        if positive_label is not None:
            matches = [label for label in classes if str(label) == positive_label]
            if len(matches) != 1:
                raise ValueError(
                    f"Positive class '{positive_label}' does not match exactly one training label."
                )
            positive_index = class_to_index[matches[0]]
            if positive_index != 1:
                class_to_index = {label: 1 - index for label, index in class_to_index.items()}

    elif target_spec.task_type != "multiclass_classification":
        raise ValueError(f"Unsupported target task type: {target_spec.task_type!r}.")

    encoded_train = y_train.map(class_to_index)
    encoded_test = y_test.map(class_to_index)
    if encoded_train.isna().any():
        raise ValueError("Some y_train labels could not be encoded.")
    if encoded_test.isna().any():
        unseen = y_test[encoded_test.isna()].drop_duplicates().tolist()
        raise ValueError(f"y_test contains labels not present in y_train: {unseen!r}.")

    ordered_classes = [
        label for label, _ in sorted(class_to_index.items(), key=lambda item: item[1])
    ]
    return {
        "y_train": encoded_train.astype("int64"),
        "y_test": encoded_test.astype("int64"),
        "target_label_mapping": class_to_index,
        "target_classes": ordered_classes,
    }
    

#********************************************************************SCALING**********************************************************************

SCALER_CLASSES = {
    "StandardScaler": StandardScaler,
    "RobustScaler": RobustScaler,
    "MinMaxScaler": MinMaxScaler,
    "MaxAbsScaler": MaxAbsScaler,
    "PowerTransformer": lambda: PowerTransformer(method="yeo-johnson"),
    "QuantileTransformer": lambda: QuantileTransformer(output_distribution="normal"),
}

SCALER_METHODS = {
    "standard_scaler": "StandardScaler",
    "standardscaler": "StandardScaler",
    "robust_scaler": "RobustScaler",
    "robustscaler": "RobustScaler",
    "minmax_scaler": "MinMaxScaler",
    "minmaxscaler": "MinMaxScaler",
    "maxabs_scaler": "MaxAbsScaler",
    "maxabsscaler": "MaxAbsScaler",
    "power_transformer": "PowerTransformer",
    "powertransformer": "PowerTransformer",
    "quantile_transformer": "QuantileTransformer",
    "quantiletransformer": "QuantileTransformer",
}


def scale_numeric_columns(state: State) -> dict:
    X_train = state["X_train"].copy()
    X_test = state["X_test"].copy()
    fitted_scalers: dict[str, dict] = {}
    report, skipped = [], {}

    model_name = state.get("selected_model")
    model_info = MODEL_REGISTRY.get(model_name) if model_name else None
    if model_name and model_info is None:
        raise ValueError(f"Unknown selected model: {model_name!r}")
    model_needs_scaling = bool(model_info and model_info["needs_scaling"])

    for step in _preprocessing_steps(state):
        if step.preprocessing_action != "scale_numeric_column":
            continue
        if not _step_applies_to_selected_model(step, state):
            continue

        method = step.method.strip().casefold().replace("-", "_").replace(" ", "_")
        scaler_name = SCALER_METHODS.get(method)
        if scaler_name is None:
            for col in step.columns_affected:
                skipped[col] = f"unsupported scaling method: {step.method!r}"
            continue

        for col in step.columns_affected or []:
            if col in fitted_scalers or col in skipped:
                continue
            if not model_needs_scaling:
                skipped[col] = f"selected model {model_name!r} does not require scaling"
                continue
            if col not in X_train.columns or col not in X_test.columns:
                skipped[col] = "column is not present in both train and test data"
                continue
            if (
                not pd.api.types.is_numeric_dtype(X_train[col])
                or pd.api.types.is_bool_dtype(X_train[col])
                or not pd.api.types.is_numeric_dtype(X_test[col])
                or pd.api.types.is_bool_dtype(X_test[col])
            ):
                skipped[col] = "scaling requires numeric, non-boolean columns"
                continue
            if X_train[col].isna().any() or X_test[col].isna().any():
                skipped[col] = "impute missing values before scaling"
                continue
            if X_train.empty:
                skipped[col] = "training data is empty"
                continue

            scaler = (
                QuantileTransformer(
                    n_quantiles=min(1000, len(X_train)),
                    output_distribution="normal",
                    random_state=42,
                )
                if scaler_name == "QuantileTransformer"
                else SCALER_CLASSES[scaler_name]()
            )
            try:
                train_values = X_train[[col]].astype("float64")
                test_values = X_test[[col]].astype("float64")
                scaled_train = scaler.fit_transform(train_values).ravel()
                scaled_test = scaler.transform(test_values).ravel()
            except (TypeError, ValueError) as exc:
                skipped[col] = f"{scaler_name} failed: {exc}"
                continue

            X_train[col] = scaled_train
            X_test[col] = scaled_test
            fitted_scalers[col] = {
                "method": scaler_name,
                "scaler": scaler,
            }
            report.append({
                "column": col,
                "method": scaler_name,
                "train_rows_fitted": len(X_train),
                "test_rows_transformed": len(X_test),
            })

    return {
        "X_train": X_train,
        "X_test": X_test,
        "scaler_map": fitted_scalers,
        "scaling_report": report,
        "skipped_scaling": skipped,
    }

#********************************************************************ADDING MISSING INDICATOR COLUMNS**********************************************************************

def add_missing_indicator_column(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()
    X_test: pd.DataFrame = state["X_test"].copy()

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []
    
    requested_cols: list[str] = []
    for step in steps:
        action = step.preprocessing_action
        affected_columns = step.columns_affected or []
        if action == "add_missing_indicator_column":
            if not _step_applies_to_selected_model(step, state):
                continue
            for affected_col in affected_columns:
                if affected_col not in requested_cols:
                    requested_cols.append(affected_col)
            

    added, skipped = [], {}

    for col in requested_cols:
        if col not in X_train.columns or col not in X_test.columns:
            skipped[col] = "column is not present in both train and test data"
            continue

        n_missing_train = int(X_train[col].isnull().sum())
        if n_missing_train == 0:
            skipped[col] = "no missing values in train, indicator would be a constant 0"
            continue
        if n_missing_train == len(X_train):
            skipped[col] = "all values missing in train, indicator would be a constant 1"
            continue

        new_col = f"{col}_was_missing"
        if new_col in X_train.columns or new_col in X_test.columns:
            skipped[col] = f"'{new_col}' already exists"
            continue

        X_train[new_col] = X_train[col].isnull().astype("int8")
        n_missing_test = int(X_test[col].isnull().sum())
        X_test[new_col] = X_test[col].isnull().astype("int8")

        added.append({
            "source_column": col,
            "indicator_column": new_col,
            "train_missing_count": n_missing_train,
            "train_missing_pct": round(100 * n_missing_train / len(X_train), 2),
            "test_missing_count": n_missing_test,
        })


    return {
        "X_train": X_train,
        "X_test": X_test,
        "added_missing_indicator_columns": added,
        "skipped_missing_indicator_columns": skipped
    }


#********************************************************************GROUPING RARE CATEGORIES**********************************************************************

def group_rare_categories(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()
    X_test: pd.DataFrame = state["X_test"].copy()

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []

    column_registry = _column_registry_info(state)
    semantic_type = {name: info.get("semantic_type") for name, info in column_registry.items()}

    rare_category_map: dict[str, dict] = {}
    report, skipped = [], {}

    for step in steps:
        if step.preprocessing_action != "group_rare_categories":
            continue
        if not _step_applies_to_selected_model(step, state):
            continue

        min_freq = step.rare_category_min_frequency or 0.01
        label = step.rare_category_label or "Other"

        for col in step.columns_affected or []:
            if col in rare_category_map or col in skipped:
                continue  

            if col not in X_train.columns or col not in X_test.columns:
                skipped[col] = "column is not present in both train and test data"
                continue

            if semantic_type.get(col) != "categorical_nominal":
                skipped[col] = f"semantic type is '{semantic_type.get(col, 'unknown')}', only categorical_nominal is grouped"
                continue

            series = X_train[col].astype("object")
            counts = series.dropna().value_counts()  
            if counts.empty:
                skipped[col] = "column is entirely missing in train"
                continue

            threshold = min_freq * counts.sum()
            rare = counts[counts < threshold].index.tolist()
            frequent = counts[counts >= threshold].index.tolist()

            if len(rare) < 2:
                skipped[col] = f"fewer than 2 rare categories at min_frequency={min_freq}"
                continue
            if not frequent:
                skipped[col] = "every category is rare at this threshold"
                continue

            final_label = label
            while final_label in frequent:      
                final_label += "_grouped"

            X_train[col] = series.where(~series.isin(rare), final_label)
            test_series = X_test[col].astype("object")
            X_test[col] = test_series.where(
                test_series.isna() | test_series.isin(frequent),
                final_label,
            )

            rare_category_map[col] = {
                "frequent_categories": frequent,
                "label": final_label,
                "min_frequency": min_freq,
            }
            report.append({
                "column": col,
                "n_categories_before": int(len(counts)),
                "n_categories_after": int(len(frequent) + 1),
                "n_rare_grouped": int(len(rare)),
                "rows_affected_train": int(counts[rare].sum()),
            })

    return {
        "X_train": X_train,
        "X_test": X_test,
        "rare_category_map": rare_category_map,
        "grouped_rare_categories_report": report,
        "skipped_group_rare_categories": skipped,
    }


#********************************************************************TRANSFORMING NUMERIC DISTRIBUTION**********************************************************************

SUPPORTED_DISTRIBUTION_METHODS = {"log1p", "sqrt", "yeo_johnson"}
NON_NEGATIVE_ONLY_METHODS = {"log1p", "sqrt"}
TRANSFORMABLE_TYPES = {"numeric_continuous", "numeric_discrete"}


def transform_numeric_distribution(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()
    X_test: pd.DataFrame = state["X_test"].copy()

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []

    column_registry = _column_registry_info(state)
    semantic_type = {name: info.get("semantic_type") for name, info in column_registry.items()}

    fitted_transforms: dict[str, dict] = {}  
    report, skipped = [], {}

    for step in steps:
        if step.preprocessing_action != "transform_numeric_distribution":
            continue
        if not _step_applies_to_selected_model(step, state):
            continue

        method = step.method.strip().lower()

        for col in step.columns_affected or []:
            if col in fitted_transforms or col in skipped:
                continue  

            if method not in SUPPORTED_DISTRIBUTION_METHODS:
                skipped[col] = f"unsupported method '{step.method}', supported: {sorted(SUPPORTED_DISTRIBUTION_METHODS)}"
                continue

            if col not in X_train.columns or col not in X_test.columns:
                skipped[col] = "column is not present in both train and test data"
                continue

            if semantic_type.get(col) not in TRANSFORMABLE_TYPES:
                skipped[col] = f"semantic type is '{semantic_type.get(col, 'unknown')}', only numeric_continuous / numeric_discrete are transformed"
                continue

            if not pd.api.types.is_numeric_dtype(X_train[col]) or pd.api.types.is_bool_dtype(X_train[col]):
                skipped[col] = f"dtype is {X_train[col].dtype}, not a numeric column"
                continue

            series = X_train[col].astype("float64")
            non_null = series.dropna()                 
            test_series = X_test[col].astype("float64")
            test_non_null = test_series.dropna()

            if non_null.nunique() < 2:
                skipped[col] = "constant (or all-missing) in train, nothing to transform"
                continue

            invalid_values = pd.concat([non_null, test_non_null])
            if method in NON_NEGATIVE_ONLY_METHODS and not invalid_values.empty and invalid_values.min() < 0:
                skipped[col] = (
                    f"{method} needs values >= 0 in train and test, "
                    f"minimum is {invalid_values.min():.4g}; use yeo_johnson instead"
                )
                continue

           
            transformer = None
            if method == "log1p":
                transformed = np.log1p(series)
                transformed_test = np.log1p(test_series)
            elif method == "sqrt":
                transformed = np.sqrt(series)
                transformed_test = np.sqrt(test_series)
            else:  
                transformer = PowerTransformer(method="yeo-johnson", standardize=False)  # scaling is a separate node
                transformed = pd.Series(
                    transformer.fit_transform(series.to_frame()).ravel(),
                    index=series.index,
                )
                transformed_test = pd.Series(
                    transformer.transform(test_series.to_frame()).ravel(),
                    index=test_series.index,
                )

            if (
                not np.isfinite(transformed.dropna()).all()
                or not np.isfinite(transformed_test.dropna()).all()
            ):
                skipped[col] = f"{method} produced non-finite values, column left unchanged in both splits"
                continue

            skew_before = float(non_null.skew())
            skew_after = float(transformed.dropna().skew())

            X_train[col] = transformed
            X_test[col] = transformed_test

            fitted_transforms[col] = {
                "method": method,
                "transformer": transformer,                       
                "lambda": float(transformer.lambdas_[0]) if transformer is not None else None,
            }
            report.append({
                "column": col,
                "method": method,
                "lambda": fitted_transforms[col]["lambda"],
                "skew_before_train": round(skew_before, 3),
                "skew_after_train": round(skew_after, 3),
                "test_rows_transformed": len(X_test),
            })

    return {
        "X_train": X_train,
        "X_test": X_test,
        "numeric_transform_map": fitted_transforms,
        "transformed_numeric_report": report,
        "skipped_transform_numeric": skipped,
    }


#********************************************************************OUTLIER HANDLING**********************************************************************

SUPPORTED_OUTLIER_METHODS = {"winsorize", "clip"}
OUTLIER_TYPES = {"numeric_continuous", "numeric_discrete"}


def handle_outliers(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()
    X_test: pd.DataFrame = state["X_test"].copy()

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []

    column_registry = _column_registry_info(state)
    semantic_type = {name: info.get("semantic_type") for name, info in column_registry.items()}

    outlier_bounds_map: dict[str, dict] = {}   
    report, skipped = [], {}

    for step in steps:
        if step.preprocessing_action != "handle_outliers":
            continue
        if not _step_applies_to_selected_model(step, state):
            continue

        method = step.method.strip().lower()
        low_p = step.winsorize_lower_percentile if step.winsorize_lower_percentile is not None else 0.01
        high_p = step.winsorize_upper_percentile if step.winsorize_upper_percentile is not None else 0.99

        for col in step.columns_affected or []:
            if col in outlier_bounds_map or col in skipped:
                continue  

            if method not in SUPPORTED_OUTLIER_METHODS:
                skipped[col] = f"unsupported method '{step.method}', supported: {sorted(SUPPORTED_OUTLIER_METHODS)}"
                continue

            if col not in X_train.columns or col not in X_test.columns:
                skipped[col] = "column is not present in both train and test data"
                continue

            if semantic_type.get(col) not in OUTLIER_TYPES:
                skipped[col] = f"semantic type is '{semantic_type.get(col, 'unknown')}', only numeric_continuous / numeric_discrete are handled"
                continue

            if not pd.api.types.is_numeric_dtype(X_train[col]) or pd.api.types.is_bool_dtype(X_train[col]):
                skipped[col] = f"dtype is {X_train[col].dtype}, not a numeric column"
                continue

            series = X_train[col].astype("float64")
            non_null = series.dropna()               

            if non_null.nunique() < 2:
                skipped[col] = "constant (or all-missing) in train, nothing to cap"
                continue

            if percentage_of_outliers(non_null) == 0.0:
                skipped[col] = "no outliers detected in train"
                continue

            
            if method == "clip":
                lower, upper, rule = compute_outlier_bounds(non_null)
                if lower is None:
                    skipped[col] = f"could not define bounds with rule '{rule}' (zero spread in train)"
                    continue
            else:  
                if not (0 <= low_p < high_p <= 1):
                    skipped[col] = f"invalid winsorize percentiles: lower={low_p}, upper={high_p}"
                    continue
                lower, upper = float(non_null.quantile(low_p)), float(non_null.quantile(high_p))
                rule = f"percentile_{low_p}_{high_p}"
                if lower == upper:
                    skipped[col] = "winsorize bounds are identical, capping would flatten the column"
                    continue

            n_clipped = int(((non_null < lower) | (non_null > upper)).sum())
            X_train[col] = series.clip(lower=lower, upper=upper)  
            test_series = X_test[col].astype("float64")
            n_clipped_test = int(((test_series < lower) | (test_series > upper)).sum())
            X_test[col] = test_series.clip(lower=lower, upper=upper)

            outlier_bounds_map[col] = {
                "method": method,
                "rule": rule,
                "lower": float(lower),
                "upper": float(upper),
            }
            report.append({
                "column": col,
                "method": method,
                "rule": rule,
                "lower": round(float(lower), 4),
                "upper": round(float(upper), 4),
                "n_values_capped_train": n_clipped,
                "pct_values_capped_train": round(100 * n_clipped / len(non_null), 2),
                "n_values_capped_test": n_clipped_test,
            })

    return {
        "X_train": X_train,
        "X_test": X_test,
        "outlier_bounds_map": outlier_bounds_map,
        "handled_outliers_report": report,
        "skipped_handle_outliers": skipped,
    }


SUPPORTED_TEXT_METHODS = {"tfidf", "bow"}

#********************************************************************TEXT VECTORIZATION**********************************************************************

def convert_text_to_vectors(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()
    X_test: pd.DataFrame = state["X_test"].copy()

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []

    column_registry = _column_registry_info(state)
    semantic_type = {name: info.get("semantic_type") for name, info in column_registry.items()}

    text_vectorizer_map: dict[str, dict] = {}   
    report, skipped = [], {}

    for step in steps:
        if step.preprocessing_action != "convert_text_to_vectors":
            continue
        if not _step_applies_to_selected_model(step, state):
            continue

        method = step.method.strip().lower()
        max_features = step.text_max_features or 500
        ngram_min = step.text_ngram_min or 1
        ngram_max = step.text_ngram_max or ngram_min
        min_df = step.text_min_df or 2
        stop_words = "english" if step.text_stop_words_english else None

        param_error = None
        if method not in SUPPORTED_TEXT_METHODS:
            param_error = f"unsupported method '{step.method}', supported: {sorted(SUPPORTED_TEXT_METHODS)}"
        elif not (1 <= ngram_min <= ngram_max <= 3):
            param_error = f"invalid ngram range: ({ngram_min}, {ngram_max}), must satisfy 1 <= min <= max <= 3"
        elif max_features < 1 or min_df < 1:
            param_error = f"invalid settings: max_features={max_features}, min_df={min_df}"

        for col in step.columns_affected or []:
            if col in text_vectorizer_map or col in skipped:
                continue 

            if param_error:
                skipped[col] = param_error
                continue

            if col not in X_train.columns or col not in X_test.columns:
                skipped[col] = "column is not present in both train and test data"
                continue

            if semantic_type.get(col) != "text":
                skipped[col] = f"semantic type is '{semantic_type.get(col, 'unknown')}', only 'text' columns are vectorized"
                continue

            if pd.api.types.is_numeric_dtype(X_train[col]) or pd.api.types.is_bool_dtype(X_train[col]):
                skipped[col] = f"dtype is {X_train[col].dtype}, not a text column"
                continue

            non_null = X_train[col].dropna().astype(str)
            if non_null.str.strip().eq("").all():
                skipped[col] = "no text in train (empty or all missing)"
                continue

            vectorizer_cls = TfidfVectorizer if method == "tfidf" else CountVectorizer
            vectorizer = vectorizer_cls(
                max_features=max_features,
                ngram_range=(ngram_min, ngram_max),
                min_df=min_df,
                stop_words=stop_words,
                lowercase=True,
                dtype=np.float32,
            )

            try:
                vectorizer.fit(non_null)
            except ValueError as e:
                skipped[col] = f"vectorizer could not be fitted: {e}"
                continue

            matrix = vectorizer.transform(X_train[col].fillna("").astype(str))
            test_matrix = vectorizer.transform(X_test[col].fillna("").astype(str))

            prefix = "tfidf" if method == "tfidf" else "bow"
            feature_names = [f"{col}_{prefix}_{i}" for i in range(matrix.shape[1])]
            if any(name in X_train.columns or name in X_test.columns for name in feature_names):
                skipped[col] = f"output column names like '{feature_names[0]}' already exist"
                continue

            vec_df = pd.DataFrame(matrix.toarray(), index=X_train.index, columns=feature_names)
            test_vec_df = pd.DataFrame(test_matrix.toarray(), index=X_test.index, columns=feature_names)
            X_train = pd.concat([X_train.drop(columns=[col]), vec_df], axis=1)
            X_test = pd.concat([X_test.drop(columns=[col]), test_vec_df], axis=1)

            text_vectorizer_map[col] = {
                "method": method,
                "vectorizer": vectorizer,
                "feature_names": feature_names,
                "terms": vectorizer.get_feature_names_out().tolist(),
            }
            report.append({
                "column": col,
                "method": method,
                "n_features": int(matrix.shape[1]),
                "ngram_range": (ngram_min, ngram_max),
                "min_df": min_df,
                "stop_words": stop_words,
                "pct_empty_vectors_train": round(100 * float((matrix.getnnz(axis=1) == 0).mean()), 2),
                "pct_empty_vectors_test": round(100 * float((test_matrix.getnnz(axis=1) == 0).mean()), 2),
            })

    return {
        "X_train": X_train,
        "X_test": X_test,
        "text_vectorizer_map": text_vectorizer_map,
        "vectorized_text_report": report,
        "skipped_convert_text": skipped,
    }

#********************************************************************FEATURE ENGINEERING**********************************************************************

from agent.profile import ColumnInfo

try:
    from pandas.tseries.api import guess_datetime_format
except ImportError:
    guess_datetime_format = None

CYCLICAL_PERIODS = {"quarter": 4, "month": 12, "dayofweek": 7, "dayofyear": 366, "hour": 24}

NUMERIC = {"numeric_continuous", "numeric_discrete"}
ARITHMETIC = NUMERIC | {"binary"}
CATEGORICAL = {"categorical_nominal", "categorical_ordinal", "binary"}

SOURCE_RULES = {
    "ratio_of_two_columns":          (2, 2,    [ARITHMETIC]),
    "difference_of_two_columns":     (2, 2,    [ARITHMETIC]),
    "interaction_of_columns":        (2, 3,    [ARITHMETIC]),
    "polynomial_term":               (1, 1,    [NUMERIC]),
    "group_aggregate":               (2, 2,    [CATEGORICAL, NUMERIC]),   # [group, value]
    "datetime_component":            (1, 1,    [{"datetime"}]),
    "cyclical_encoding_of_datetime": (1, 1,    [{"datetime"}]),
    "binning_numeric_column":        (1, 1,    [NUMERIC]),
    "category_count_or_frequency":   (1, 1,    [CATEGORICAL]),
    "text_statistic":                (1, 1,    [{"text"}]),
    "log_transformed_copy":          (1, 1,    [NUMERIC]),
    "missing_value_count_per_row":   (1, None, [None]),
}
LEARNED_TYPES = {"group_aggregate", "binning_numeric_column", "category_count_or_frequency"}


def apply_engineered_feature(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    ft, src, name = spec["feature_type"], spec["source_columns"], spec["new_feature_name"]
    p, learned = spec["params"], spec["learned"]
    num = lambda c: pd.to_numeric(df[c], errors="coerce").astype("float64")
    out = {}

    with np.errstate(all="ignore"):
        if ft == "ratio_of_two_columns":
            out[name] = num(src[0]) / num(src[1])

        elif ft == "difference_of_two_columns":
            out[name] = num(src[0]) - num(src[1])

        elif ft == "interaction_of_columns":
            product = num(src[0])
            for c in src[1:]:
                product = product * num(c)
            out[name] = product

        elif ft == "polynomial_term":
            out[name] = num(src[0]) ** p["degree"]

        elif ft == "log_transformed_copy":
            out[name] = np.log1p(num(src[0]))

        elif ft == "group_aggregate":
            group = df[src[0]].astype("object")
            out[name] = group.map(learned["mapping"]).astype("float64").fillna(learned["fallback"])

        elif ft in ("datetime_component", "cyclical_encoding_of_datetime"):
            dt = pd.to_datetime(df[src[0]], format=learned.get("datetime_format"), errors="coerce")
            comp = p["datetime_component"]
            if comp == "is_weekend":
                vals = (dt.dt.dayofweek >= 5).astype("float64").where(dt.notna())
            else:
                vals = getattr(dt.dt, comp).astype("float64")
            if ft == "datetime_component":
                out[name] = vals
            else:
                angle = 2 * np.pi * vals / CYCLICAL_PERIODS[comp]
                out[f"{name}_sin"] = np.sin(angle)
                out[f"{name}_cos"] = np.cos(angle)

        elif ft == "binning_numeric_column":
            out[name] = pd.cut(
                num(src[0]), bins=[-np.inf, *learned["edges"], np.inf], labels=False
            ).astype("float64")

        elif ft == "category_count_or_frequency":
            s = df[src[0]].astype("object")
            vals = s.map(learned["mapping"]).astype("float64")
            out[name] = vals.where(s.isna(), vals.fillna(0.0))   

        elif ft == "text_statistic":
            missing = df[src[0]].isna()
            txt = df[src[0]].astype("object").fillna("").astype(str)
            n_chars = txt.str.len()
            n_words = txt.str.split().str.len()
            stat = p["text_statistic"]
            if stat == "char_count":
                vals = n_chars
            elif stat == "word_count":
                vals = n_words
            elif stat == "avg_word_length":
                vals = txt.str.replace(r"\s+", "", regex=True).str.len() / n_words.replace(0, np.nan)
            elif stat == "digit_count":
                vals = txt.str.count(r"\d")
            else:  # uppercase_ratio
                vals = txt.str.count(r"[A-Z]") / n_chars.replace(0, np.nan)
            out[name] = vals.astype("float64").where(~missing)

        elif ft == "missing_value_count_per_row":
            out[name] = df[src].isnull().sum(axis=1).astype("float64")

    return pd.DataFrame(out, index=df.index).replace([np.inf, -np.inf], np.nan)


def feature_engineering(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()
    X_test: pd.DataFrame = state["X_test"].copy()

    plan = state.get("plan")
    steps = plan.feature_engineering_steps if plan else []

    column_registry = _column_registry_info(state)
    semantic_type = {name: info.get("semantic_type") for name, info in column_registry.items()}
    new_registry_entries: list = []

    engineered_feature_map: dict[str, dict] = {} 
    report, skipped = [], {}

    for step in steps:
        name, ft = step.new_feature_name, step.feature_type
        src = list(step.source_columns or [])

        if name in engineered_feature_map or name in skipped:
            continue  

        if not name.isidentifier():
            skipped[name] = "name must be letters, digits and underscores only, so models like XGBoost accept it"
            continue

        if step.leakage_risk == "high":
            skipped[name] = "planner marked leakage_risk=high"
            continue

        out_names = [f"{name}_sin", f"{name}_cos"] if ft == "cyclical_encoding_of_datetime" else [name]
        clash = [c for c in out_names if c in X_train.columns or c in X_test.columns]
        if clash:
            skipped[name] = f"output column(s) already exist: {clash}"
            continue

        min_n, max_n, type_sets = SOURCE_RULES[ft]
        if len(src) < min_n or (max_n is not None and len(src) > max_n):
            skipped[name] = f"{ft} needs {min_n}" + (f" to {max_n}" if max_n != min_n else "") + f" source columns, got {len(src)}"
            continue
        if len(set(src)) != len(src):
            skipped[name] = "duplicate source columns"
            continue
        absent = [c for c in src if c not in X_train.columns or c not in X_test.columns]
        if absent:
            skipped[name] = f"source column(s) are not present in both splits: {absent}"
            continue

        bad = None
        for i, c in enumerate(src):
            allowed = type_sets[min(i, len(type_sets) - 1)]
            if allowed is not None and semantic_type.get(c) not in allowed:
                bad = f"'{c}' has semantic type '{semantic_type.get(c, 'unknown')}', {ft} needs one of {sorted(allowed)}"
                break
        if bad:
            skipped[name] = bad
            continue

        params, error = {}, None
        if ft == "polynomial_term":
            params["degree"] = step.polynomial_degree or 2
            if params["degree"] not in (2, 3):
                error = f"polynomial_degree must be 2 or 3, got {params['degree']}"
        elif ft in ("datetime_component", "cyclical_encoding_of_datetime"):
            comp = step.datetime_component
            params["datetime_component"] = comp
            if comp is None:
                error = "datetime_component is required for this feature type"
            elif ft == "cyclical_encoding_of_datetime" and comp not in CYCLICAL_PERIODS:
                error = f"'{comp}' is not cyclical, use one of {sorted(CYCLICAL_PERIODS)}"
        elif ft == "text_statistic":
            params["text_statistic"] = step.text_statistic or "word_count"
        elif ft == "group_aggregate":
            params["aggregate_function"] = step.aggregate_function or "mean"
        elif ft == "binning_numeric_column":
            params["n_bins"] = step.n_bins or 5
            params["strategy"] = step.binning_strategy or "quantile"
            if not 2 <= params["n_bins"] <= 20:
                error = f"n_bins must be between 2 and 20, got {params['n_bins']}"
        elif ft == "category_count_or_frequency":
            params["frequency_mode"] = step.frequency_mode or "frequency"
        if error:
            skipped[name] = error
            continue

        learned: dict = {}

        if ft == "group_aggregate":
            group_col, value_col = src
            func = params["aggregate_function"]
            values = pd.to_numeric(X_train[value_col], errors="coerce")
            groups = X_train[group_col].astype("object")
            if groups.nunique() > 0.5 * groups.notna().sum():
                skipped[name] = "group column has too many unique values (groups of ~1 row), the aggregate would just echo each row's own value"
                continue
            fallback = values.agg(func)
            if pd.isna(fallback):
                skipped[name] = "value column has no usable numbers in train"
                continue
            learned = {
                "mapping": values.groupby(groups).agg(func).dropna().to_dict(),
                "fallback": float(fallback),  
            }

        elif ft == "binning_numeric_column":
            x = pd.to_numeric(X_train[src[0]], errors="coerce").dropna()
            if x.nunique() < 2:
                skipped[name] = "constant (or all-missing) in train, nothing to bin"
                continue
            if params["strategy"] == "quantile":
                edges = x.quantile(np.linspace(0, 1, params["n_bins"] + 1)[1:-1]).to_numpy()
            else:
                edges = np.linspace(x.min(), x.max(), params["n_bins"] + 1)[1:-1]
            edges = np.unique(edges)
            if edges.size == 0:
                skipped[name] = "could not compute bin edges"
                continue
            learned = {"edges": [float(e) for e in edges]}

        elif ft == "category_count_or_frequency":
            counts = X_train[src[0]].astype("object").value_counts(dropna=True)
            if counts.empty:
                skipped[name] = "column is entirely missing in train"
                continue
            table = counts / counts.sum() if params["frequency_mode"] == "frequency" else counts
            learned = {"mapping": table.astype("float64").to_dict()}

        elif ft in ("datetime_component", "cyclical_encoding_of_datetime"):
            col = X_train[src[0]]
            fmt = None
            if not pd.api.types.is_datetime64_any_dtype(col):
                if pd.api.types.is_numeric_dtype(col):
                    skipped[name] = f"dtype is {col.dtype}, not a date/time column"
                    continue
                first = col.dropna()
                if guess_datetime_format is not None and not first.empty:
                    try:
                        fmt = guess_datetime_format(str(first.iloc[0]))   
                    except Exception:
                        fmt = None
            learned = {"datetime_format": fmt}

        spec = {
            "feature_type": ft,
            "source_columns": src,
            "new_feature_name": name,
            "params": params,
            "learned": learned,
        }

        new_cols = apply_engineered_feature(X_train, spec)
        new_test_cols = apply_engineered_feature(X_test, spec)

        if new_cols.isna().all().any():
            skipped[name] = "all values missing in train (source column not numeric / not parsable?)"
            continue
        if (new_cols.nunique(dropna=True) < 2).all():
            skipped[name] = ("constant in train, adds no information "
                             "(for missing_value_count_per_row this also happens if imputation already ran)")
            continue

        X_train = pd.concat([X_train, new_cols], axis=1)
        X_test = pd.concat([X_test, new_test_cols], axis=1)
        engineered_feature_map[name] = {**spec, "output_columns": out_names}

        is_discrete = (
            ft in {"datetime_component", "binning_numeric_column", "missing_value_count_per_row"}
            or (ft == "category_count_or_frequency" and params["frequency_mode"] == "count")
            or (ft == "text_statistic" and params["text_statistic"] in {"char_count", "word_count", "digit_count"})
        )
        sem = "numeric_discrete" if is_discrete else "numeric_continuous"
        for c in out_names:
            semantic_type[c] = sem
            new_registry_entries.append(ColumnInfo(
                name=c, semantic_type=sem, role="feature", suggested_encoding="none",
                confidence=1.0, reason=f"engineered by feature_engineering: {step.formula_description}",
            ))

        report.append({
            "feature": name,
            "feature_type": ft,
            "output_columns": out_names,
            "fitted_on_train": ft in LEARNED_TYPES,
            "pct_missing_train": round(100 * float(new_cols.isna().mean().mean()), 2),
            "pct_missing_test": round(100 * float(new_test_cols.isna().mean().mean()), 2),
        })

    result = {
        "X_train": X_train,
        "X_test": X_test,
        "engineered_feature_map": engineered_feature_map,
        "engineered_features_report": report,
        "skipped_feature_engineering": skipped,
    }
    if column_registry and new_registry_entries:
        result["column_registry"] = {
            **column_registry,
            **{entry.name: entry.model_dump() for entry in new_registry_entries},
        }
    return result


#********************************************************************FEATURE SELECTION**********************************************************************

RANDOM_STATE = 42
METHOD_ORDER = [
    "remove_near_constant_features",
    "remove_highly_correlated_features",
    "mutual_information_ranking",
    "l1_regularization_selection",
    "tree_importance_ranking",
    "permutation_importance_ranking",
    "recursive_feature_elimination",
]
FILTER_METHODS = set(METHOD_ORDER[:2])   


def feature_selection(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()

    plan = state.get("plan")
    fs = plan.feature_selection if plan else None

    methods: list[str] = []
    if fs is not None:
        methods = list(fs.pre_filters or [])
        if fs.selection_method != "none":
            methods.append(fs.selection_method)
        methods = sorted(set(methods), key=METHOD_ORDER.index)

    stages, skipped, dropped_all = [], {}, []

    numeric_cols = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()
    non_numeric = [c for c in X_train.columns if c not in numeric_cols]
    candidates = list(numeric_cols)

    if not methods:
        skipped["all"] = "no plan, or selection_method is 'none' and no pre_filters"
        return {
            "X_train": X_train,
            "feature_selection_map": {
                "kept_columns": list(X_train.columns),
                "dropped_columns": [],
                "non_numeric_columns_left_untouched": non_numeric,
            },
            "feature_selection_report": stages,
            "skipped_feature_selection": skipped,
        }


    y_fit, y_problem, task = None, None, None
    if any(m not in FILTER_METHODS for m in methods):
        y = state.get("y_train")
        if isinstance(y, pd.DataFrame):
            y = y.iloc[:, 0] if y.shape[1] == 1 else None
        elif y is not None and not isinstance(y, pd.Series):
            arr = np.asarray(y).ravel()
            y = pd.Series(arr, index=X_train.index) if arr.size == len(X_train) else None

        if y is None:
            y_problem = "y_train is missing, has several columns, or does not match X_train"
        elif not y.index.equals(X_train.index):
            y_problem = "y_train index does not match X_train index"
        else:
            y_valid = y[y.notna()]
            task = fs.task_type
            if task is None:
                numeric_y = pd.api.types.is_numeric_dtype(y_valid) and not pd.api.types.is_bool_dtype(y_valid)
                is_regression = numeric_y and (y_valid.nunique() > 20 or not np.all(np.mod(y_valid, 1) == 0))
                task = "regression" if is_regression else "classification"

            if task == "classification":
                y_fit = pd.Series(pd.factorize(y_valid)[0], index=y_valid.index)
                if y_fit.nunique() < 2:
                    y_fit, y_problem = None, "target has fewer than 2 classes in train"
            else:
                y_num = pd.to_numeric(y_valid, errors="coerce")
                if y_num.isna().any():
                    y_problem = "task_type is regression but the target is not numeric"
                else:
                    y_fit = y_num.astype("float64")

    for method in methods:
        n_before = len(candidates)
        drop, details, skip_reason = [], {}, None
        supervised = method not in FILTER_METHODS

        if n_before < 2:
            skipped[method] = "fewer than 2 numeric feature columns left"
            continue

        try:
            if method == "remove_near_constant_features":
                share = fs.near_constant_dominant_share or 0.995
                if not 0.5 <= share <= 1.0:
                    skip_reason = f"near_constant_dominant_share must be between 0.5 and 1, got {share}"
                else:
                    for c in candidates:
                        top = X_train[c].value_counts(normalize=True, dropna=True)
                        if top.empty or top.iloc[0] >= share:
                            drop.append(c)
                    details = {"dominant_share_threshold": share}

            elif method == "remove_highly_correlated_features":
                thr = fs.correlation_threshold or 0.9
                if not 0.5 <= thr < 1.0:
                    skip_reason = f"correlation_threshold must be in [0.5, 1), got {thr}"
                else:
                    corr = X_train[candidates].astype("float64").corr().abs().fillna(0.0)
                    corr = corr.where(~np.eye(len(corr), dtype=bool), 0.0)
                    alive, pairs = list(candidates), []
                    while len(alive) > 1:
                        sub = corr.loc[alive, alive]
                        i, j = np.unravel_index(np.argmax(sub.to_numpy()), sub.shape)
                        if sub.iat[i, j] <= thr:
                            break
                        a, b = alive[i], alive[j]
                        victim, partner = (a, b) if sub[a].mean() >= sub[b].mean() else (b, a)
                        pairs.append({"dropped": victim, "partner": partner, "abs_corr": round(float(sub.iat[i, j]), 4)})
                        alive.remove(victim)
                    drop = [c for c in candidates if c not in alive]
                    details = {"correlation_threshold": thr, "pairs": pairs}

            else:  
                if y_fit is None:
                    skip_reason = f"supervised method needs a usable target: {y_problem}"
                else:
                    is_clf = task == "classification"
                    Xs = X_train.loc[y_fit.index, candidates].astype("float64")
                    Xs = Xs.fillna(Xs.median()).fillna(0.0)
                    k = max(1, min(fs.top_k_features or max(5, math.ceil(n_before / 2)), n_before))
                    keep, scores, ascending, score_name = [], None, False, ""

                    if method == "mutual_information_ranking":
                        discrete = np.array([
                            Xs[c].nunique() <= 10 and bool(np.all(np.mod(Xs[c], 1) == 0)) for c in candidates
                        ])
                        mi = mutual_info_classif if is_clf else mutual_info_regression
                        scores = pd.Series(
                            mi(Xs, y_fit, discrete_features=discrete, random_state=RANDOM_STATE), index=candidates
                        )
                        keep = scores.sort_values(ascending=False).head(k).index.tolist()
                        score_name = "mutual_information"

                    elif method == "l1_regularization_selection":
                        Z = StandardScaler().fit_transform(Xs)  
                        if is_clf:
                            C = fs.l1_C or 0.1
                            model = LogisticRegression(
                                penalty="l1", solver="saga", C=C, max_iter=5000, random_state=RANDOM_STATE
                            ).fit(Z, y_fit)
                            coefs = np.abs(model.coef_).max(axis=0)  
                            details["l1_C"] = C
                        else:
                            model = LassoCV(cv=5, random_state=RANDOM_STATE, max_iter=10000).fit(Z, y_fit)
                            coefs = np.abs(model.coef_)
                            details["lasso_alpha"] = float(model.alpha_)
                        scores = pd.Series(coefs, index=candidates)
                        keep = scores[scores > 1e-8].index.tolist()
                        score_name = "abs_coefficient"

                    elif method == "tree_importance_ranking":
                        RF = RandomForestClassifier if is_clf else RandomForestRegressor
                        model = RF(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1).fit(Xs, y_fit)
                        scores = pd.Series(model.feature_importances_, index=candidates)
                        keep = scores.sort_values(ascending=False).head(k).index.tolist()
                        score_name = "impurity_importance"

                    elif method == "permutation_importance_ranking":
                        RF = RandomForestClassifier if is_clf else RandomForestRegressor
                        strat = y_fit if (is_clf and y_fit.value_counts().min() >= 2) else None
                        # inner split of X_train only: fit on one part, permute on the other
                        X_a, X_b, y_a, y_b = sklearn_train_test_split(
                            Xs, y_fit, test_size=0.25, random_state=RANDOM_STATE, stratify=strat
                        )
                        model = RF(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1).fit(X_a, y_a)
                        pi = permutation_importance(model, X_b, y_b, n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
                        scores = pd.Series(pi.importances_mean, index=candidates)
                        keep = scores[scores > 0].sort_values(ascending=False).head(k).index.tolist()
                        score_name = "permutation_importance_mean"

                    else:  # recursive_feature_elimination
                        RF = RandomForestClassifier if is_clf else RandomForestRegressor
                        rfe = RFE(
                            estimator=RF(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
                            n_features_to_select=k,
                            step=max(1, math.ceil(0.1 * n_before)),
                        ).fit(Xs, y_fit)
                        scores = pd.Series(rfe.ranking_, index=candidates)
                        keep = [c for c, s in zip(candidates, rfe.support_) if s]
                        ascending, score_name = True, "rfe_ranking (1 = kept)"

                    if not keep:
                        skip_reason = f"{method} kept no features (all scores zero), column set left unchanged"
                    else:
                        drop = [c for c in candidates if c not in keep]
                        details.update({
                            "score_name": score_name,
                            "top_scores": {
                                c: round(float(v), 5)
                                for c, v in scores.sort_values(ascending=ascending).head(20).items()
                            },
                        })
        except Exception as e:
            skip_reason = f"{method} failed: {type(e).__name__}: {e}"

        if skip_reason:
            skipped[method] = skip_reason
            continue
        if not drop:
            skipped[method] = "nothing to drop"
            continue
        if len(drop) >= n_before:
            skipped[method] = "would drop every feature, column set left unchanged"
            continue

        X_train = X_train.drop(columns=drop)
        candidates = [c for c in candidates if c not in drop]
        dropped_all.extend(drop)

        stage = {
            "method": method,
            "supervised": supervised,
            "n_before": n_before,
            "n_after": len(candidates),
            "dropped": drop,
            **details,
        }
        if supervised:
            stage["task_type"] = task
            stage["task_type_inferred"] = fs.task_type is None
            stage["plan_requires_cv_wrapping"] = bool(fs.must_run_inside_cross_validation)
        stages.append(stage)

    return {
        "X_train": X_train,
        "feature_selection_map": {
            "kept_columns": list(X_train.columns),
            "dropped_columns": dropped_all,
            "non_numeric_columns_left_untouched": non_numeric,
        },
        "feature_selection_report": stages,
        "skipped_feature_selection": skipped,
    }

#********************************************************************PREPROCESSING NODE**********************************************************************


def _validate_preprocessing_alignment(state: State, stage: str) -> None:
    X_train, X_test = state.get("X_train"), state.get("X_test")
    y_train, y_test = state.get("y_train"), state.get("y_test")
    if not isinstance(X_train, pd.DataFrame) or not isinstance(X_test, pd.DataFrame):
        raise TypeError(f"{stage}: X_train and X_test must be pandas DataFrames.")
    if not isinstance(y_train, pd.Series) or not isinstance(y_test, pd.Series):
        raise TypeError(f"{stage}: y_train and y_test must be pandas Series.")
    if not X_train.columns.equals(X_test.columns):
        train_only = X_train.columns.difference(X_test.columns).tolist()
        test_only = X_test.columns.difference(X_train.columns).tolist()
        raise ValueError(
            f"{stage}: train/test feature schemas differ; "
            f"train-only={train_only}, test-only={test_only}."
        )
    if not X_train.index.equals(y_train.index):
        raise ValueError(f"{stage}: X_train and y_train indices are not aligned.")
    if not X_test.index.equals(y_test.index):
        raise ValueError(f"{stage}: X_test and y_test indices are not aligned.")


def preprocessing_node(state: State) -> dict:
    """Execute the planner's preprocessing decisions on aligned train/test splits."""
    plan = state.get("plan")
    if plan is None:
        raise ValueError("A modeling plan is required to run preprocessing.")

    working_state = dict(state)
    planned_model = select_model(working_state)["selected_model"]
    if working_state.get("selected_model") not in {None, planned_model}:
        raise ValueError(
            f"selected_model {working_state['selected_model']!r} does not match "
            f"the plan's primary model {planned_model!r}."
        )
    working_state["selected_model"] = planned_model

    planned_target = plan.target.target_column_name
    if working_state.get("target_column") not in {None, planned_target}:
        raise ValueError(
            f"target_column {working_state['target_column']!r} does not match "
            f"the plan's target {planned_target!r}."
        )
    working_state["target_column"] = planned_target

    _validate_preprocessing_alignment(working_state, "before preprocessing")

    action_order = {
        "add_missing_indicator_column": 0,
        "impute_missing_values": 1,
        "group_rare_categories": 2,
        "transform_numeric_distribution": 3,
        "handle_outliers": 4,
        "convert_text_to_vectors": 5,
        "encode_categorical_column": 6,
        "scale_numeric_column": 7,
    }
    ordered_steps = sorted(plan.preprocessing_steps, key=lambda step: step.step_number)
    unknown_actions = [
        step.preprocessing_action
        for step in ordered_steps
        if step.preprocessing_action not in action_order
    ]
    if unknown_actions:
        raise ValueError(f"Unsupported preprocessing actions in plan: {unknown_actions}.")
    planned_order = [action_order[step.preprocessing_action] for step in ordered_steps]
    if planned_order != sorted(planned_order):
        raise ValueError(
            "The plan's preprocessing step order conflicts with the executor's safe order "
            "(missing indicators, imputation, rare categories, numeric transforms, outliers, "
            "text vectorization, categorical encoding, scaling)."
        )

    result: dict = {
        "selected_model": working_state["selected_model"],
        "target_column": working_state["target_column"],
    }
    stage_reports = []
    stages = [
        ("data_cleaning", data_cleaning),
        ("drop_columns", drop_columns),
        ("feature_engineering", feature_engineering),
        ("missing_value_analysis", analyze_missing_values),
        ("missing_indicators", add_missing_indicator_column),
        ("imputation", impute_missing_values),
        ("rare_category_grouping", group_rare_categories),
        ("numeric_distribution_transforms", transform_numeric_distribution),
        ("outlier_handling", handle_outliers),
        ("text_vectorization", convert_text_to_vectors),
        ("categorical_encoding", encode_categorical_columns),
    ]

    for stage_name, stage_function in stages:
        updates = stage_function(working_state)
        if not isinstance(updates, dict):
            raise TypeError(f"{stage_name} must return a dictionary of state updates.")
        working_state.update(updates)
        result.update(updates)
        _validate_preprocessing_alignment(working_state, stage_name)
        stage_reports.append({
            "stage": stage_name,
            "rows_train": len(working_state["X_train"]),
            "rows_test": len(working_state["X_test"]),
            "features": len(working_state["X_train"].columns),
        })

    feature_selection_plan = plan.feature_selection
    has_requested_selection = (
        feature_selection_plan.selection_method != "none"
        or bool(feature_selection_plan.pre_filters)
    )
    if has_requested_selection and feature_selection_plan.must_run_inside_cross_validation:
        kept_columns = list(working_state["X_train"].columns)
        updates = {
            "feature_selection_map": {
                "kept_columns": kept_columns,
                "dropped_columns": [],
                "non_numeric_columns_left_untouched": [
                    col for col in kept_columns
                    if not pd.api.types.is_numeric_dtype(working_state["X_train"][col])
                ],
            },
            "feature_selection_report": [],
            "skipped_feature_selection": {
                "all": (
                    "deferred: the plan requires feature selection to be fitted inside "
                    "cross-validation, which this standalone preprocessing node cannot do"
                )
            },
        }
        selection_status = "deferred_to_cross_validation"
    else:
        updates = feature_selection(working_state)
        working_state.update(updates)
        kept_columns = updates["feature_selection_map"]["kept_columns"]
        working_state["X_test"] = working_state["X_test"][kept_columns]
        updates["X_test"] = working_state["X_test"]
        selection_status = "executed"
    working_state.update(updates)
    result.update(updates)
    _validate_preprocessing_alignment(working_state, "feature_selection")
    stage_reports.append({
        "stage": "feature_selection",
        "status": selection_status,
        "rows_train": len(working_state["X_train"]),
        "rows_test": len(working_state["X_test"]),
        "features": len(working_state["X_train"].columns),
    })

    updates = scale_numeric_columns(working_state)
    working_state.update(updates)
    result.update(updates)
    _validate_preprocessing_alignment(working_state, "scaling")
    stage_reports.append({
        "stage": "scaling",
        "rows_train": len(working_state["X_train"]),
        "rows_test": len(working_state["X_test"]),
        "features": len(working_state["X_train"].columns),
    })

    updates = encoder_for_target_column(working_state)
    working_state.update(updates)
    result.update(updates)
    _validate_preprocessing_alignment(working_state, "target encoding")

    remaining_missing = {
        split_name: {
            col: int(count)
            for col, count in frame.isna().sum().items()
            if count
        }
        for split_name, frame in (
            ("train", working_state["X_train"]),
            ("test", working_state["X_test"]),
        )
    }
    warnings = []
    if any(remaining_missing.values()):
        warnings.append("Some feature values remain missing after preprocessing.")

    result["preprocessing_node_report"] = {
        "selected_model": working_state["selected_model"],
        "stages": stage_reports,
        "final_train_shape": list(working_state["X_train"].shape),
        "final_test_shape": list(working_state["X_test"].shape),
        "remaining_missing_values": remaining_missing,
        "warnings": warnings,
    }
    return result