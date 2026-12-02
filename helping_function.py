import pandas as pd

def choose_outlier_method(series):
    skewness = series.skew()

    if abs(skewness) <= 0.5:
        return "z_score"
    else:
        return "iqr"

def detect_outliers(series):
    method = choose_outlier_method(series)

    if method == "z_score":
        mean = series.mean()
        std = series.std()

        if std == 0 or pd.isna(std):
            return series != series  # all False

        return abs((series - mean) / std) > 3

    else:
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        return (series < lower) | (series > upper)

def percentage_of_outliers(series):
    series = series.dropna()

    if len(series) == 0:
        return 0.0

    outliers = detect_outliers(series)
    return round(outliers.sum() / len(series) * 100, 2)


def compute_outlier_bounds(series):
    series = series.dropna()
    if series.empty:
        return None, None, "no_non_missing_values"

    method = choose_outlier_method(series)
    if method == "z_score":
        mean = series.mean()
        std = series.std()
        if std == 0 or pd.isna(std):
            return None, None, "z_score_zero_spread"
        return mean - 3 * std, mean + 3 * std, "z_score_3std"

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0 or pd.isna(iqr):
        return None, None, "iqr_zero_spread"
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr, "iqr_1.5"


def find_potential_ids(dataframe):
    potential_ids = []
    row_count = len(dataframe)
    if row_count == 0:
        return potential_ids

    id_tokens = {"id", "uuid", "guid", "index", "identifier", "key", "code"}
    for column in dataframe.columns:
        values = dataframe[column].dropna()
        if values.empty:
            continue
        name_tokens = set(str(column).lower().replace("-", "_").split("_"))
        unique_ratio = values.nunique() / len(values)
        name_suggests_id = bool(name_tokens.intersection(id_tokens))
        numeric_sequence = (
            pd.api.types.is_numeric_dtype(dataframe[column])
            and unique_ratio >= 0.98
        )
        if unique_ratio >= 0.9 and (name_suggests_id or numeric_sequence):
            potential_ids.append(column)
    return potential_ids


def find_text_columns(dataframe):
    text_columns = []
    for column in dataframe.columns:
        series = dataframe[column]
        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            continue
        values = series.dropna().astype(str)
        if values.empty:
            continue
        average_length = values.str.len().mean()
        unique_ratio = values.nunique() / len(values)
        if average_length >= 30 or (average_length >= 10 and unique_ratio >= 0.5):
            text_columns.append(column)
    return text_columns



