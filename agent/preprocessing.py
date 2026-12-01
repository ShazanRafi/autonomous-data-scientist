from agent.planner import cleaning_step_to_function_kwargs
from llm import gemini_llm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from registry import MODEL_REGISTRY
from helping_function import detect_outliers, percentage_of_outliers, compute_outlier_bounds
from data_cleaning_functions import *
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, MaxAbsScaler, PowerTransformer, QuantileTransformer
from state import State
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
import math
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import RFE, mutual_info_classif, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LogisticRegression

def choosing_target_column(state: State) ->dict:
    pass

def train_test_split(state: State)-> dict:
    target = state['target_column']
    df = state['dataframe']
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return{
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }

def select_model(state: State)-> dict:
    plan = state["plan"]

    selected_model = next(
        model.name
        for model in plan.candidate_models
        if model.role == "primary"
    )

    return {"selected_model": selected_model}
#********************************************************************REMOVING USELESS COLUMNS*******************************************************************

def drop_columns(state: State) -> dict:

    plan = state["plan"]
    decisions = plan.columns_to_drop

    target_name = state.get("target_column")
    X_train = state["X_train"]

    skipped = []
    drop_log = {}

    for d in decisions:
        col = d.column_name

        if col not in X_train.columns:
            skipped.append({"column": col, "reason": "not found in X_train (possibly hallucinated or already dropped)"})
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

    return {
        "X_train": X_train[input_columns],
        "input_columns_after_dropping": input_columns,
        "column_registry": {c: i for c, i in state["column_registry"].items() if c in input_columns},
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
    y_train = state["y_train"].copy()

    cleaning_reports = []

    for step in state["plan"].cleaning_steps:

        kwargs = cleaning_step_to_function_kwargs(step)
        cleaning_function = CLEANING_FUNCTIONS[step.cleaning_action]

        if step.cleaning_action in {
            "remove_rows_with_missing_target",
            "remove_rows_that_are_completely_empty"
        }:
            X_train, y_train = cleaning_function(
                X_train, y_train, **kwargs
            )

        elif step.cleaning_action == "remove_duplicate_rows_by_key_columns":
            X_train, report = cleaning_function(X_train, **kwargs)
            cleaning_reports.append(report)

        else:
            X_train = cleaning_function(X_train, **kwargs)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "cleaning_reports": cleaning_reports
    }


#**********************************************************************IMPUTATION********************************************************************

def analyze_missing_values(state: State) -> dict:

    X_train = state["X_train"]

    column_types = {}
    column_registry = state["column_registry"]
    for col, info in column_registry.items():
        semantic_type = info["semantic_type"]
        column_types[col] = semantic_type

    missing_report = {}

    for col in X_train.columns:
        n_missing = int(X_train[col].isnull().sum())
        if n_missing == 0:
            continue

        non_missing_values = X_train[col].dropna()
        kind = column_types.get(col, "unknown")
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

def choose_imputer(state: State) -> dict:
    report = state["missing_report"]
    model_name = state["selected_model"]
    handles_nan = MODEL_REGISTRY[model_name].get("native_missing", False)

    column_registry = state["column_registry"]

    numeric_columns = [
        col for col, info in column_registry.items()
        if info["semantic_type"].startswith("numeric")
    ]

    n_rows = len(state["X_train"])
    n_numeric = len(numeric_columns)

    DROP_PCT = 60
    INDICATOR_PCT = 5
    KNN_MAX_PCT = 30

    knn_ok = n_numeric >= 3 and n_rows <= 20_000

    plan, reasoning = {}, {}

    for col, r in report.items():
        pct = r["missing_percentage"]
        kind = r["kind"]
        is_numeric = kind.startswith("numeric")

        if pct > DROP_PCT:
            plan[col] = {"strategy": "drop", "add_indicator": False}
            reasoning[col] = f"{pct}% missing, too much to impute reliably"
            continue

        if handles_nan and is_numeric:
            plan[col] = {"strategy": "passthrough", "add_indicator": False}
            reasoning[col] = f"{model_name} handles NaN natively"
            continue

        indicator = pct >= INDICATOR_PCT

        if is_numeric:
            skewed = abs(r["skewness"]) >= 1 or r["percentage_of_outlier"] > 5
            if pct <= KNN_MAX_PCT and pct >= INDICATOR_PCT and knn_ok:
                strategy = "knn"
                why = f"{pct}% missing, KNN uses neighbouring rows"
            elif skewed:
                strategy = "median"
                why = f"Skewed or outlier-heavy, median is robust ({pct}% missing)"
            else:
                strategy = "mean"
                why = f"Roughly symmetric, mean is fine ({pct}% missing)"

        elif kind == "binary" or r["unique_values"] == 2:
            strategy, why = "most_frequent", f"Binary column, mode ({pct}% missing)"

        elif kind in ("categorical_nominal", "categorical_ordinal"):
            if pct < INDICATOR_PCT:
                strategy, why = "most_frequent", f"Few missing ({pct}%), mode"
            else:
                strategy, why = "constant", f"{pct}% missing, treat as its own 'Missing' category"
                indicator = False  
        else:
            strategy, why = "most_frequent", f"Unknown type, safe default ({pct}% missing)"

        plan[col] = {"strategy": strategy, "add_indicator": indicator}
        reasoning[col] = why

    return {"imputer_plan": plan, "imputer_reasoning": reasoning}

#*******************************************************************ENCODING*******************************************************************

def choose_encoder(state:State) ->dict:
    X_train = state['X_train']
    column_info = {}
    plan = {}
    reasoning = {}
    column_registry = state["column_registry"]
    for col, info in column_registry.items():
        column_info[col] = {
            'semantic_type': info["semantic_type"],
            'ordinal_order': info['ordinal_order'],
            'role': info['role']
        }
        
    for col in X_train:

        if column_info[col]['semantic_type'] == 'id':
            plan[col] = {'strategy': 'drop', 'ordinal_order': False}
            reasoning[col] = {"ID-like column, no predictive value"}

        elif column_info[col]['semantic_type'].startswith('numeric') or column_info[col]['semantic_type'] == 'binary' and pd.api.types.is_numeric_dtype(X_train[col]):
            plan[col] = None
            reasoning[col] = {'Numeric Column does not need to be Encoded'}

        elif column_info[col]['semantic_type'] == "categorical_nominal":
            plan[col] = {'strategy': 'one_hot_encoding', 'ordinal_order': False}
            reasoning[col] = {'Nominal categorical features have no inherent ordering, so One-Hot Encoding represents each category independently without introducing artificial ordinal relationships.'}

        elif column_info[col]['semantic_type'] == 'categorical_ordinal':
            plan[col] = {'strategy': 'ordinal encoding', 'ordinal_order': column_info[col]['ordinal_order']}
            reasoning[col] = {'Ordinal categorical features have an inherent order or ranking. Ordinal Encoding preserves this ordering by assigning numerical values according to the category hierarchy.'}

        elif column_info[col]['semantic_type'] == 'constant':
            plan[col] = {'strategy': 'drop', 'ordinal_order': False}
            reasoning[col] = {'Constant features contain only one unique value and therefore provide no discriminative information to the model. Dropping them reduces unnecessary features without losing useful information.'}

        elif column_info[col]['semantic_type'] == ['text' or 'datetime']:
            plan[col] = None
            reasoning[col] = {'Text and datetime features require specialized preprocessing rather than conventional categorical encoding. Text features may require TF-IDF vectorization, while datetime features can be extracted into meaningful components such as year, month, day, and hour.'}

        else:
            plan[col] = None
            reasoning[col] = None

    return {'encoding_plan': plan, 'encoding_reasoning': reasoning}

    
def encoder_for_target_column(state: State) ->dict:
    pass
    

#********************************************************************SCALING**********************************************************************            

def should_scale(state: State) -> dict:
    selected_models = state['selected_model']
    need_scaling = {}
    for model in selected_models:
        need_scaling['model'] = MODEL_REGISTRY["model"]["needs_scaling"]
    return {'should_scale': need_scaling}


def analyze_scaling_needs(state: State)-> dict:
    X_train = state['X_train']
    numerical_columns = X_train.select_dtypes(include="number")
    scaling_report = {}
    for col in numerical_columns.items():
        outlier = detect_outliers(col)
        outlier_percentage = percentage_of_outliers(col)
        scaling_report[f"scaling_report_of_{col}"] = {
            'unique_values': col.nunique(),
            'mean': col.mean(),
            'std': col.std(),
            'min': col.min(),
            'max': col.max(),
            'skewness': col.skew(),
            'outlier': outlier,
            'percentage_of_outlier': outlier_percentage,
            'is_constant': col.nunique()<=1,
            'missing_percentage': round(float(col.isna().mean() * 100), 2),
            'is_binary': col.nunique() == 2 and set(col.dropna().unique()).issubset({0, 1})
        }

    return {'scaling_report': scaling_report}

SCALER_CLASSES = {
    "StandardScaler": StandardScaler,
    "RobustScaler": RobustScaler,
    "MinMaxScaler": MinMaxScaler,
    "MaxAbsScaler": MaxAbsScaler,
    "PowerTransformer": lambda: PowerTransformer(method="yeo-johnson"),
    "QuantileTransformer": lambda: QuantileTransformer(output_distribution="normal"),
}

def choose_scaler(state: State)-> dict:
    need_scale = state['should_scale']
    scaling_report = state['scaling_report']

    needs = any(need_scale.values()) if isinstance(need_scale, dict) else bool(need_scale)
    if not needs:
        return {
            "scaler_plan": {},
            "scaler_reasoning": {"all": "Selected model does not need scaling"},
        }

    plan, reasoning = {}, {}

    for col, report in scaling_report.items():
        outlier_percentage = report["percentage_of_outlier"]
        skew = report["skewness"]
        skew = abs(skew) if skew == skew else 0 
        if report["is_constant"]:
            plan[col] = None
            reasoning[col] = "Constant column, carries no information; consider dropping it"
        elif report["is_binary"]:
            plan[col] = None
            reasoning[col] = "Binary 0/1 column, already on a common scale"
        elif skew >= 2 and report["unique_values"] > 20:
            plan[col] = "QuantileTransformer"
            reasoning[col] = f"Very skewed (|skew|={skew:.2f})"
        elif skew >= 1:
            plan[col] = "PowerTransformer"
            reasoning[col] = f"Moderately skewed (|skew|={skew:.2f})"
        elif outlier_percentage > 5:
            plan[col] = "RobustScaler"
            reasoning[col] = f"{outlier_percentage:.1f}% outliers"
        elif report["min"] >= 0 and outlier_percentage <= 1 and report["unique_values"] <= 20:
            plan[col] = "MinMaxScaler"
            reasoning[col] = "Non-negative, low cardinality, no outliers"
        else:
            plan[col] = "StandardScaler"
            reasoning[col] = "Roughly symmetric with few outliers"

    return {"scaler_plan": plan, "scaler_reasoning": reasoning}

#********************************************************************ADDING MISSING INDICATOR COLUMNS**********************************************************************

def add_missing_indicator_column(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []
    
    requested_cols: list[str] = []
    for step in steps:
        action = step.preprocessing_action
        affected_columns = step.columns_affected or []
        if action == "add_missing_indicator_column":
            for affected_col in affected_columns:
                if affected_col not in requested_cols:
                    requested_cols.append(affected_col)
            

    added, skipped = [], {}

    for col in requested_cols:
        if col not in X_train.columns:
            skipped[col] = "column not found in X_train(dropped earlier?)"
            continue

        n_missing_train = int(X_train[col].isnull().sum())
        if n_missing_train == 0:
            skipped[col] = "no missing values in train, indicator would be a constant 0"
            continue
        if n_missing_train == len(X_train):
            skipped[col] = "all values missing in train, indicator would be a constant 1"
            continue

        new_col = f"{col}_was_missing"
        if new_col in X_train.columns:
            skipped[col] = f"'{new_col}' already exists"
            continue

        X_train[new_col] = X_train[col].isnull().astype("int8")

        added.append({
            "source_column": col,
            "indicator_column": new_col,
            "train_missing_count": n_missing_train,
            "train_missing_pct": round(100 * n_missing_train / len(X_train), 2),
        })


    return {
        "X_train": X_train,
        "added_missing_indicator_columns": added,
        "skipped_missing_indicator_columns": skipped
    }


#********************************************************************GROUPING RARE CATEGORIES**********************************************************************

def group_rare_categories(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []

    registry = state.get("column_registry")
    semantic_type = {c.name: c.semantic_type for c in registry.columns} if registry else {}

    rare_category_map: dict[str, dict] = {}
    report, skipped = [], {}

    for step in steps:
        if step.preprocessing_action != "group_rare_categories":
            continue

        min_freq = step.rare_category_min_frequency or 0.01
        label = step.rare_category_label or "Other"

        for col in step.columns_affected or []:
            if col in rare_category_map or col in skipped:
                continue  

            if col not in X_train.columns:
                skipped[col] = "column not found in X_train (dropped earlier?)"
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

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []

    registry = state.get("column_registry")
    semantic_type = {c.name: c.semantic_type for c in registry.columns} if registry else {}

    fitted_transforms: dict[str, dict] = {}  
    report, skipped = [], {}

    for step in steps:
        if step.preprocessing_action != "transform_numeric_distribution":
            continue

        method = step.method.strip().lower()

        for col in step.columns_affected or []:
            if col in fitted_transforms or col in skipped:
                continue  

            if method not in SUPPORTED_DISTRIBUTION_METHODS:
                skipped[col] = f"unsupported method '{step.method}', supported: {sorted(SUPPORTED_DISTRIBUTION_METHODS)}"
                continue

            if col not in X_train.columns:
                skipped[col] = "column not found in X_train (dropped earlier?)"
                continue

            if semantic_type.get(col) not in TRANSFORMABLE_TYPES:
                skipped[col] = f"semantic type is '{semantic_type.get(col, 'unknown')}', only numeric_continuous / numeric_discrete are transformed"
                continue

            if not pd.api.types.is_numeric_dtype(X_train[col]) or pd.api.types.is_bool_dtype(X_train[col]):
                skipped[col] = f"dtype is {X_train[col].dtype}, not a numeric column"
                continue

            series = X_train[col].astype("float64")
            non_null = series.dropna()                 

            if non_null.nunique() < 2:
                skipped[col] = "constant (or all-missing) in train, nothing to transform"
                continue

            if method in NON_NEGATIVE_ONLY_METHODS and non_null.min() < 0:
                skipped[col] = f"{method} needs values >= 0, train min is {non_null.min():.4g}; use yeo_johnson instead"
                continue

           
            transformer = None
            if method == "log1p":
                transformed = np.log1p(series)
            elif method == "sqrt":
                transformed = np.sqrt(series)
            else:  
                transformer = PowerTransformer(method="yeo-johnson", standardize=False)  # scaling is a separate node
                transformed = pd.Series(
                    transformer.fit_transform(series.to_frame()).ravel(),
                    index=series.index,
                )

            if not np.isfinite(transformed.dropna()).all():
                skipped[col] = f"{method} produced inf/NaN values on train, column left unchanged"
                continue

            skew_before = float(non_null.skew())
            skew_after = float(transformed.dropna().skew())

            X_train[col] = transformed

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
            })

    return {
        "X_train": X_train,
        "numeric_transform_map": fitted_transforms,
        "transformed_numeric_report": report,
        "skipped_transform_numeric": skipped,
    }


#********************************************************************OUTLIER HANDLING**********************************************************************

SUPPORTED_OUTLIER_METHODS = {"winsorize", "clip"}
OUTLIER_TYPES = {"numeric_continuous", "numeric_discrete"}


def handle_outliers(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []

    registry = state.get("column_registry")
    semantic_type = {c.name: c.semantic_type for c in registry.columns} if registry else {}

    outlier_bounds_map: dict[str, dict] = {}   
    report, skipped = [], {}

    for step in steps:
        if step.preprocessing_action != "handle_outliers":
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

            if col not in X_train.columns:
                skipped[col] = "column not found in X_train (dropped earlier?)"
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
            })

    return {
        "X_train": X_train,
        "outlier_bounds_map": outlier_bounds_map,
        "handled_outliers_report": report,
        "skipped_handle_outliers": skipped,
    }


SUPPORTED_TEXT_METHODS = {"tfidf", "bow"}

#********************************************************************TEXT VECTORIZATION**********************************************************************

def convert_text_to_vectors(state: State) -> dict:
    X_train: pd.DataFrame = state["X_train"].copy()

    plan = state.get("plan")
    steps = plan.preprocessing_steps if plan else []

    registry = state.get("column_registry")
    semantic_type = {c.name: c.semantic_type for c in registry.columns} if registry else {}

    text_vectorizer_map: dict[str, dict] = {}   
    report, skipped = [], {}

    for step in steps:
        if step.preprocessing_action != "convert_text_to_vectors":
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

            if col not in X_train.columns:
                skipped[col] = "column not found in X_train (dropped earlier?)"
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

            prefix = "tfidf" if method == "tfidf" else "bow"
            feature_names = [f"{col}_{prefix}_{i}" for i in range(matrix.shape[1])]
            if any(name in X_train.columns for name in feature_names):
                skipped[col] = f"output column names like '{feature_names[0]}' already exist"
                continue

            vec_df = pd.DataFrame(matrix.toarray(), index=X_train.index, columns=feature_names)
            X_train = pd.concat([X_train.drop(columns=[col]), vec_df], axis=1)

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
            })

    return {
        "X_train": X_train,
        "text_vectorizer_map": text_vectorizer_map,
        "vectorized_text_report": report,
        "skipped_convert_text": skipped,
    }

#********************************************************************FEATURE ENGINEERING**********************************************************************

from agent.profile import ColumnInfo, ColumnRegistry 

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

    plan = state.get("plan")
    steps = plan.feature_engineering_steps if plan else []

    registry = state.get("column_registry")
    semantic_type = {c.name: c.semantic_type for c in registry.columns} if registry else {}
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
        clash = [c for c in out_names if c in X_train.columns]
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
        absent = [c for c in src if c not in X_train.columns]
        if absent:
            skipped[name] = f"source column(s) not found in X_train (dropped earlier?): {absent}"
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

        if new_cols.isna().all().any():
            skipped[name] = "all values missing in train (source column not numeric / not parsable?)"
            continue
        if (new_cols.nunique(dropna=True) < 2).all():
            skipped[name] = ("constant in train, adds no information "
                             "(for missing_value_count_per_row this also happens if imputation already ran)")
            continue

        X_train = pd.concat([X_train, new_cols], axis=1)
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
        })

    result = {
        "X_train": X_train,
        "engineered_feature_map": engineered_feature_map,
        "engineered_features_report": report,
        "skipped_feature_engineering": skipped,
    }
    if registry and new_registry_entries:
        result["column_registry"] = ColumnRegistry(columns=[*registry.columns, *new_registry_entries])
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
                        X_a, X_b, y_a, y_b = train_test_split(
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