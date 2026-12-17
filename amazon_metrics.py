import numpy as np
import pandas as pd


# ============================================================
# 1. SEQUENCE DEVIATION
# ============================================================

def sequence_deviation(actual, predicted):

    actual = list(actual)
    predicted = list(predicted)

    if len(actual) != len(predicted):
        raise ValueError("Sequences must have equal length.")

    if len(set(actual)) != len(actual):
        raise ValueError("Actual sequence contains duplicates.")

    if len(set(predicted)) != len(predicted):
        raise ValueError("Predicted sequence contains duplicates.")

    if set(actual) != set(predicted):
        raise ValueError("Sequences must contain the same elements.")

    if actual[0] != predicted[0]:
        raise ValueError("Starting station must match.")

    # Official score.py appends the starting station
    # to the end of both sequences.
    actual = actual + [actual[0]]
    predicted = predicted + [predicted[0]]

    # Official sequence deviation excludes first and last
    actual = actual[1:-1]
    predicted = predicted[1:-1]

    n = len(actual)

    if n < 2:
        return 0.0

    actual_positions = {
        stop: i for i, stop in enumerate(actual)
    }

    positions = [
        actual_positions[stop]
        for stop in predicted
    ]

    deviation = sum(
        abs(positions[i] - positions[i - 1]) - 1
        for i in range(1, len(positions))
    )

    return (2 / (n * (n - 1))) * deviation


# ============================================================
# 2. ERP DYNAMIC PROGRAMMING
# Official ERP cost and edit count
# ============================================================

def erp_alignment(actual, predicted, normalized_travel_times, g=1000):

    actual = list(actual)
    predicted = list(predicted)

    # Official score.py includes the repeated station
    actual = actual + [actual[0]]
    predicted = predicted + [predicted[0]]

    n = len(actual)
    m = len(predicted)

    # ERP costs
    dp = np.zeros((n + 1, m + 1), dtype=float)

    # Number of edits associated with optimal ERP alignment
    edits = np.zeros((n + 1, m + 1), dtype=int)

    for i in range(1, n + 1):
        dp[i, 0] = i * g
        edits[i, 0] = i

    for j in range(1, m + 1):
        dp[0, j] = j * g
        edits[0, j] = j

    for i in range(1, n + 1):

        for j in range(1, m + 1):

            stop_actual = actual[i - 1]
            stop_predicted = predicted[j - 1]

            substitution_cost = normalized_travel_times.loc[
                stop_actual,
                stop_predicted
            ]

            option_1 = (
                dp[i - 1, j - 1] + substitution_cost
            )

            option_2 = (
                dp[i - 1, j] + g
            )

            option_3 = (
                dp[i, j - 1] + g
            )

            best = min(option_1, option_2, option_3)

            dp[i, j] = best

            # Same tie-breaking order as official score.py
            if best == option_1:

                edits[i, j] = (
                    edits[i - 1, j - 1]
                    + int(stop_actual != stop_predicted)
                )

            elif best == option_2:

                edits[i, j] = edits[i - 1, j] + 1

            else:

                edits[i, j] = edits[i, j - 1] + 1

    return float(dp[n, m]), int(edits[n, m])


# ============================================================
# 3. NORMALIZED TRAVEL TIMES
# ============================================================

def normalize_travel_times(travel_matrix):

    if not isinstance(travel_matrix, pd.DataFrame):
        raise TypeError(
            "travel_matrix must be a pandas DataFrame "
            "indexed by stop IDs."
        )

    T = travel_matrix.copy()

    values = T.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Travel-time matrix contains non-finite values."
        )

    mean_t = values.mean()
    std_t = values.std()

    if std_t == 0:
        raise ValueError(
            "Travel-time matrix has zero standard deviation."
        )

    Y = (values - mean_t) / std_t

    normalized = Y - np.min(Y)

    return pd.DataFrame(
        normalized,
        index=T.index,
        columns=T.columns
    )


# ============================================================
# 4. ERP EDIT AND ERP NORM
# ============================================================

def erp_edit(actual, predicted, normalized_travel_times):

    norm, edit = erp_alignment(
        actual,
        predicted,
        normalized_travel_times
    )

    return edit


def erp_norm(actual, predicted, normalized_travel_times):

    norm, edit = erp_alignment(
        actual,
        predicted,
        normalized_travel_times
    )

    return norm


# ============================================================
# 5. ZONE SEQUENCE DEVIATION
# Separate diagnostic metric
# ============================================================

def zone_sequence_deviation(actual_zones, predicted_zones):

    actual_zones = list(actual_zones)
    predicted_zones = list(predicted_zones)

    if len(actual_zones) != len(predicted_zones):
        return np.nan

    if len(set(actual_zones)) != len(actual_zones):
        return np.nan

    if len(set(predicted_zones)) != len(predicted_zones):
        return np.nan

    if set(actual_zones) != set(predicted_zones):
        return np.nan

    n = len(actual_zones)

    if n < 2:
        return 0.0

    actual_positions = {
        zone: i for i, zone in enumerate(actual_zones)
    }

    positions = [
        actual_positions[zone]
        for zone in predicted_zones
    ]

    deviation = sum(
        abs(positions[i] - positions[i - 1]) - 1
        for i in range(1, n)
    )

    return (2 / (n * (n - 1))) * deviation


# ============================================================
# 6. ALL MARAGNO METRICS FOR ONE ROUTE
# ============================================================

def maragno_metrics(
    actual,
    predicted,
    travel_matrix,
    actual_zones=None,
    predicted_zones=None
):

    actual = list(actual)
    predicted = list(predicted)

    # Validate stop sequences
    if len(actual) != len(predicted):
        raise ValueError("Sequences must have equal length.")

    if len(set(actual)) != len(actual):
        raise ValueError("Actual sequence contains duplicates.")

    if len(set(predicted)) != len(predicted):
        raise ValueError("Predicted sequence contains duplicates.")

    if set(actual) != set(predicted):
        raise ValueError("Sequences must contain the same stops.")

    if actual[0] != predicted[0]:
        raise ValueError("Starting station must match.")

    # Stop sequence deviation
    sd_stop = sequence_deviation(
        actual,
        predicted
    )

    # Normalize route-specific travel times
    T_norm = normalize_travel_times(
        travel_matrix
    )

    # Official ERP cost and edit count
    norm, edit = erp_alignment(
        actual,
        predicted,
        T_norm
    )

    # ERP ratio and route score
    if edit == 0:
        ratio = 0.0
        route_score = 0.0
    else:
        ratio = norm / edit
        route_score = sd_stop * ratio

    # Zone sequence deviation
    sd_zone = np.nan

    if actual_zones is not None and predicted_zones is not None:

        sd_zone = zone_sequence_deviation(
            actual_zones,
            predicted_zones
        )

    return {
        "SD_stop": sd_stop,
        "SD_zone": sd_zone,
        "ERP_edit": edit,
        "ERP_norm": norm,
        "ERP_ratio": ratio,
        "route_score": route_score
    }


# ============================================================
# 7. EVALUATION OVER ALL ROUTES
# ============================================================

def evaluate_maragno(
    actual_routes,
    predicted_routes,
    travel_matrices,
    actual_zone_routes=None,
    predicted_zone_routes=None
):

    rows = []

    for route_id, actual in actual_routes.items():

        if route_id not in predicted_routes:
            raise KeyError(
                f"Missing prediction for route {route_id}"
            )

        if route_id not in travel_matrices:
            raise KeyError(
                f"Missing travel times for route {route_id}"
            )

        predicted = predicted_routes[route_id]

        T = travel_matrices[route_id]

        actual_zones = None
        predicted_zones = None

        if actual_zone_routes is not None:
            actual_zones = actual_zone_routes[route_id]

        if predicted_zone_routes is not None:
            predicted_zones = predicted_zone_routes[route_id]

        metrics = maragno_metrics(
            actual=actual,
            predicted=predicted,
            travel_matrix=T,
            actual_zones=actual_zones,
            predicted_zones=predicted_zones
        )

        rows.append({
            "route_id": route_id,
            **metrics
        })

    results = pd.DataFrame(rows)

    print("====================================")
    print("MARAGNO EVALUATION")
    print("====================================")

    print("Routes evaluated:", len(results))

    for metric in [
        "SD_stop",
        "SD_zone",
        "ERP_edit",
        "ERP_norm",
        "ERP_ratio",
        "route_score"
    ]:

        print(
            f"{metric}: "
            f"{results[metric].mean():.6f}"
        )

    print("====================================")

    return results