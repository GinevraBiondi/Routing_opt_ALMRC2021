import joblib
import numpy as np
import pandas as pd

from pulp import *
from ortools.constraint_solver import pywrapcp
from ortools.constraint_solver import routing_enums_pb2

ranker = joblib.load(
    "models/xgbranker.pkl"
)

preprocess = joblib.load(
    "models/xgbranker_preprocess.pkl"
)

features = joblib.load(
    "models/xgbranker_features.pkl"
)

def parse_zone(zone):

    try:

        part1, rest = zone.split("-")

        z2 = int(rest.split(".")[0])

        tmp = rest.split(".")[1]

        z3 = int(tmp[:-1])

        z4 = tmp[-1]

        return part1, z2, z3, z4

    except:

        return None, None, None, None






def build_zone_transition_df(route_stops, T):

    route_id = route_stops["route_id"].iloc[0]

    station_code = route_stops["station_code"].iloc[0]

    depot_type = station_code[:3]

    zone_info = (
        route_stops
        .dropna(subset=["zone_id"])
        .groupby("zone_id")
        .agg(
            center_lat=("lat", "mean"),
            center_lon=("lng", "mean")
        )
    )

    zones = zone_info.index.tolist()

    rows = []

    for z_from in zones:

        for z_to in zones:

            if z_from == z_to:
                continue

            lat1 = zone_info.loc[z_from, "center_lat"]
            lon1 = zone_info.loc[z_from, "center_lon"]

            lat2 = zone_info.loc[z_to, "center_lat"]
            lon2 = zone_info.loc[z_to, "center_lon"]

            distance = np.sqrt(
                (lat1 - lat2) ** 2 +
                (lon1 - lon2) ** 2
            )

            if (
                z_from in T.index
                and
                z_to in T.columns
            ):
                travel_time = T.loc[z_from, z_to]
            else:
                travel_time = np.nan

            z1a, z2a, z3a, z4a = parse_zone(z_from)
            z1b, z2b, z3b, z4b = parse_zone(z_to)

            rows.append({

                "route_id": route_id,

                "depot_type": depot_type,

                "zone_from": z_from,
                "zone_to": z_to,

                "distance": distance,

                "same_z1": int(z1a == z1b),

                "same_z2":
                    int(z2a == z2b)
                    if z2a is not None and z2b is not None
                    else 0,

                "same_z3":
                    int(z3a == z3b)
                    if z3a is not None and z3b is not None
                    else 0,

                "same_z4":
                    int(z4a == z4b)
                    if z4a is not None and z4b is not None
                    else 0,

                "cross_z1":
                    int(z1a != z1b),

                "cross_z2":
                    int(z2a != z2b)
                    if z2a is not None and z2b is not None
                    else 0,

                "delta_z2":
                    abs(z2a - z2b)
                    if z2a is not None and z2b is not None
                    else -1,

                "delta_z3":
                    abs(z3a - z3b)
                    if z3a is not None and z3b is not None
                    else -1,

                "delta_z4":
                    abs(ord(z4a) - ord(z4b))
                    if z4a is not None and z4b is not None
                    else -1,

                "signed_delta_z2":
                    z2b - z2a
                    if z2a is not None and z2b is not None
                    else 0,

                "signed_delta_z3":
                    z3b - z3a
                    if z3a is not None and z3b is not None
                    else 0,

                "forward_z2":
                    int(z2b > z2a)
                    if z2a is not None and z2b is not None
                    else 0,

                "backward_z2":
                    int(z2b < z2a)
                    if z2a is not None and z2b is not None
                    else 0,

                "forward_z3":
                    int(z3b > z3a)
                    if z3a is not None and z3b is not None
                    else 0,

                "backward_z3":
                    int(z3b < z3a)
                    if z3a is not None and z3b is not None
                    else 0,

                "forward_z4":
                    int(ord(z4b) > ord(z4a))
                    if z4a is not None and z4b is not None
                    else 0,

                "backward_z4":
                    int(ord(z4b) < ord(z4a))
                    if z4a is not None and z4b is not None
                    else 0,

                "travel_time": travel_time
            })

    df = pd.DataFrame(rows)

    g = df.groupby(
        ["route_id", "zone_from"]
    )

    df["distance_rank"] = (
        g["distance"]
        .rank(
            method="dense",
            ascending=True
        )
    )

    df["travel_time_rank"] = (
        g["travel_time"]
        .rank(
            method="dense",
            ascending=True
        )
    )

    df["distance_rank_norm"] = (
        g["distance"]
        .rank(
            method="dense",
            ascending=True
        )
        /
        g["distance"]
        .transform("count")
    )

    df["travel_time_rank_norm"] = (
        g["travel_time"]
        .rank(
            method="dense",
            ascending=True
        )
        /
        g["travel_time"]
        .transform("count")
    )

    return df


def get_route_travel_matrix(
        route_id,
        travel_times_flat):

    route_tt = travel_times_flat[
        travel_times_flat["route_id"] == route_id
    ]

    if len(route_tt) == 0:
        raise ValueError(
            f"route_id {route_id} not found"
        )

    return route_tt.pivot(
        index="from_stop",
        columns="to_stop",
        values="travel_time_seconds"
    )



def solve_zone_tsp(
    transition_df,
    start_zone,
    alpha_z2=0.5,
    alpha_z3=0.25,
    bonus_same_z4=1.0,
):

    zones = sorted(
        transition_df["zone_from"].unique()
    )

    transition_df = transition_df.copy()

    # --------------------------------------------------
    # COST FUNCTION FOR XGBRANKER
    # higher score -> lower cost
    # --------------------------------------------------

    ranker_cost = (
        -transition_df["score"]
    )

    hierarchy_cost = (
        alpha_z2
        * transition_df["delta_z2"]
        +
        alpha_z3
        * transition_df["delta_z3"]
        -
        bonus_same_z4
        * transition_df["same_z4"]
    )

    transition_df["cost"] = (
        ranker_cost
        + hierarchy_cost
    )

    # --------------------------------------------------
    # COST MATRIX
    # --------------------------------------------------

    C = pd.DataFrame(
        np.inf,
        index=zones,
        columns=zones
    )

    for _, row in transition_df.iterrows():

        C.loc[
            row["zone_from"],
            row["zone_to"]
        ] = row["cost"]

    # --------------------------------------------------
    # OPEN HAMILTONIAN PATH
    # --------------------------------------------------

    n = len(zones)

    model = LpProblem(
        "ZonePath",
        LpMinimize
    )

    x = {}

    for i in zones:
        for j in zones:

            if i != j:

                x[i, j] = LpVariable(
                    f"x_{i}_{j}",
                    cat="Binary"
                )

    # --------------------------------------------------
    # OBJECTIVE
    # --------------------------------------------------

    model += lpSum(
        C.loc[i, j] * x[i, j]
        for i in zones
        for j in zones
        if i != j
    )

    # --------------------------------------------------
    # START NODE
    # --------------------------------------------------

    model += lpSum(
        x[start_zone, j]
        for j in zones
        if j != start_zone
    ) == 1

    model += lpSum(
        x[i, start_zone]
        for i in zones
        if i != start_zone
    ) == 0

    # --------------------------------------------------
    # DEGREE CONSTRAINTS
    # --------------------------------------------------

    for k in zones:

        if k == start_zone:
            continue

        model += lpSum(
            x[i, k]
            for i in zones
            if i != k
        ) <= 1

        model += lpSum(
            x[k, j]
            for j in zones
            if j != k
        ) <= 1

    # --------------------------------------------------
    # EXACTLY N-1 EDGES
    # --------------------------------------------------

    model += lpSum(
        x[i, j]
        for i in zones
        for j in zones
        if i != j
    ) == n - 1

    # --------------------------------------------------
    # MTZ SUBTOUR ELIMINATION
    # --------------------------------------------------

    u = {
        z: LpVariable(
            f"u_{idx}",
            lowBound=0,
            upBound=n
        )
        for idx, z in enumerate(zones)
    }

    for i in zones:
        for j in zones:

            if (
                i != j
                and i != start_zone
                and j != start_zone
            ):

                model += (
                    u[i]
                    - u[j]
                    + n * x[i, j]
                    <= n - 1
                )

    model.solve(
        PULP_CBC_CMD(
            msg=False
        )
    )

    # --------------------------------------------------
    # RECONSTRUCT PATH
    # --------------------------------------------------

    successor = {}

    for i in zones:
        for j in zones:

            if (
                i != j
                and value(x[i, j]) > 0.5
            ):

                successor[i] = j

    path = [start_zone]

    current = start_zone

    while current in successor:

        current = successor[current]

        if current in path:
            break

        path.append(current)

    return path




def predict_zone_sequence_tsp(
    transition_df,
    start_zone
):

    transition_df = transition_df.copy()

    X = preprocess.transform(
        transition_df[features]
    )

    transition_df["score"] = (
        ranker.predict(X)
    )

    return solve_zone_tsp(
        transition_df,
        start_zone
    )


def get_zone_representative_stop(zone_df):

    center_lat = zone_df["lat"].mean()
    center_lon = zone_df["lng"].mean()

    best_stop = None
    best_dist = np.inf

    for _, row in zone_df.iterrows():

        d = (
            (row["lat"] - center_lat) ** 2
            +
            (row["lng"] - center_lon) ** 2
        )

        if d < best_dist:

            best_dist = d
            best_stop = row["stop_id"]

    return best_stop



def build_maragno_node_matrix(
        zone_df,
        previous_stop,
        target_stop,
        route_tt):

    zone_stops = (
        zone_df["stop_id"]
        .tolist()
    )

    nodes = list(
        dict.fromkeys(
            [previous_stop]
            +
            zone_stops
            +
            [target_stop]
        )
    )

    return route_tt.loc[
        nodes,
        nodes
    ].copy()




def solve_stop_otsp(
        D,
        start_stop,
        end_stop):

    stops = list(D.index)

    n = len(stops)

    if n <= 1:
        return stops

    model = LpProblem(
        "StopOTSP",
        LpMinimize
    )

    x = {}

    for i in stops:
        for j in stops:

            if i != j:

                x[i, j] = LpVariable(
                    f"x_{i}_{j}",
                    cat="Binary"
                )

    # --------------------------------------------------
    # OBJECTIVE
    # --------------------------------------------------

    model += lpSum(
        D.loc[i, j] * x[i, j]
        for i in stops
        for j in stops
        if i != j
    )

    # --------------------------------------------------
    # START NODE
    # --------------------------------------------------

    model += lpSum(
        x[start_stop, j]
        for j in stops
        if j != start_stop
    ) == 1

    model += lpSum(
        x[i, start_stop]
        for i in stops
        if i != start_stop
    ) == 0

    # --------------------------------------------------
    # END NODE
    # --------------------------------------------------

    model += lpSum(
        x[i, end_stop]
        for i in stops
        if i != end_stop
    ) == 1

    model += lpSum(
        x[end_stop, j]
        for j in stops
        if j != end_stop
    ) == 0

    # --------------------------------------------------
    # MIDDLE NODES
    # --------------------------------------------------

    for k in stops:

        if k in [
            start_stop,
            end_stop
        ]:
            continue

        model += lpSum(
            x[i, k]
            for i in stops
            if i != k
        ) == 1

        model += lpSum(
            x[k, j]
            for j in stops
            if j != k
        ) == 1

    # --------------------------------------------------
    # MTZ
    # --------------------------------------------------

    u = {
        s: LpVariable(
            f"u_{idx}",
            lowBound=0,
            upBound=n
        )
        for idx, s
        in enumerate(stops)
    }

    for i in stops:
        for j in stops:

            if (
                i != j
                and i != start_stop
                and j != start_stop
            ):

                model += (
                    u[i]
                    - u[j]
                    + n * x[i, j]
                    <= n - 1
                )

    # --------------------------------------------------
    # SOLVER WITH HARD TIME LIMIT
    # --------------------------------------------------

    status = model.solve(
        PULP_CBC_CMD(
            msg=False,
            timeLimit=60
        )
    )

    # CBC did not finish
    if status != 1:
        return None

    # --------------------------------------------------
    # REBUILD PATH
    # --------------------------------------------------

    successor = {}

    for i in stops:
        for j in stops:

            if (
                i != j
                and value(x[i, j]) > 0.5
            ):
                successor[i] = j

    path = [start_stop]

    current = start_stop

    while current in successor:

        current = successor[current]

        if current in path:
            break

        path.append(current)

    # safety check

    if len(path) != len(stops):
        return None

    return path








def solve_zone_maragno_exact(
        zone_df,
        previous_stop,
        target_stop,
        route_tt):

    zone_stops = (
        zone_df["stop_id"]
        .tolist()
    )

    if len(zone_stops) == 0:
        return []

    if len(zone_stops) == 1:
        return zone_stops

    D = build_maragno_node_matrix(
        zone_df=zone_df,
        previous_stop=previous_stop,
        target_stop=target_stop,
        route_tt=route_tt
    )

    extended_path = solve_stop_otsp(
        D=D,
        start_stop=previous_stop,
        end_stop=target_stop
    )

    if (
        extended_path is None
        or len(extended_path) == 0
    ):
        return None

    zone_set = set(zone_stops)

    zone_path = [
        s
        for s in extended_path
        if s in zone_set
    ]

    if (
        len(zone_path)
        !=
        len(zone_stops)
    ):
        return None

    return zone_path



def solve_stop_ortools(
        D,
        start_stop,
        end_stop):

    stops = list(D.index)

    node_to_idx = {
        s: i
        for i, s in enumerate(stops)
    }

    idx_to_node = {
        i: s
        for i, s in enumerate(stops)
    }

    start_idx = node_to_idx[start_stop]
    end_idx = node_to_idx[end_stop]

    manager = pywrapcp.RoutingIndexManager(
        len(stops),
        1,
        [start_idx],
        [end_idx]
    )

    routing = pywrapcp.RoutingModel(
        manager
    )

    def callback(
            from_index,
            to_index):

        i = manager.IndexToNode(
            from_index
        )

        j = manager.IndexToNode(
            to_index
        )

        return int(D.iloc[i, j])

    transit = (
        routing.RegisterTransitCallback(
            callback
        )
    )

    routing.SetArcCostEvaluatorOfAllVehicles(
        transit
    )

    params = (
        pywrapcp
        .DefaultRoutingSearchParameters()
    )

    params.first_solution_strategy = (
        routing_enums_pb2
        .FirstSolutionStrategy
        .PATH_CHEAPEST_ARC
    )

    solution = (
        routing.SolveWithParameters(
            params
        )
    )

    if solution is None:
        return None

    route = []

    index = routing.Start(0)

    while not routing.IsEnd(index):

        node = manager.IndexToNode(index)

        route.append(
            idx_to_node[node]
        )

        index = solution.Value(
            routing.NextVar(index)
        )

    route.append(
        idx_to_node[
            manager.IndexToNode(index)
        ]
    )

    return route



def solve_zone_maragno_ortools(
        zone_df,
        previous_stop,
        target_stop,
        route_tt):

    zone_stops = (
        zone_df["stop_id"]
        .tolist()
    )

    if len(zone_stops) == 0:
        return []

    if len(zone_stops) == 1:
        return zone_stops

    D = build_maragno_node_matrix(
        zone_df=zone_df,
        previous_stop=previous_stop,
        target_stop=target_stop,
        route_tt=route_tt
    )

    extended_path = solve_stop_ortools(
        D=D,
        start_stop=previous_stop,
        end_stop=target_stop
    )

    if (
        extended_path is None
        or len(extended_path) == 0
    ):
        return None

    zone_set = set(zone_stops)

    zone_path = [
        s
        for s in extended_path
        if s in zone_set
    ]

    if len(zone_path) != len(zone_stops):
        return None

    return zone_path



def build_stop_distance_matrix(zone_df):

    stops = zone_df["stop_id"].tolist()

    coords = (
        zone_df
        .set_index("stop_id")[["lat", "lng"]]
    )

    D = pd.DataFrame(
        index=stops,
        columns=stops,
        dtype=float
    )

    for s1 in stops:

        for s2 in stops:

            if s1 == s2:

                D.loc[s1, s2] = 0

            else:

                D.loc[s1, s2] = np.sqrt(
                    (coords.loc[s1, "lat"] -
                     coords.loc[s2, "lat"]) ** 2
                    +
                    (coords.loc[s1, "lng"] -
                     coords.loc[s2, "lng"]) ** 2
                )

    return D



def nearest_neighbor(D, start):

    remaining = set(D.index)

    tour = [start]

    remaining.remove(start)

    current = start

    while remaining:

        nxt = min(
            remaining,
            key=lambda x: D.loc[current, x]
        )

        tour.append(nxt)

        remaining.remove(nxt)

        current = nxt

    return tour










def solve_zone_stops2(
        zone_df,
        start_stop=None):

    stops = zone_df["stop_id"].tolist()

    if len(stops) <= 1:
        return stops

    D = build_stop_distance_matrix(
        zone_df
    )

    if (
        start_stop is None
        or
        start_stop not in D.index
    ):
        start_stop = stops[0]

    return nearest_neighbor(
        D,
        start_stop
    )


def find_best_entry_stop(
        zone_df,
        previous_stop,
        route_stops):

    if previous_stop is None:
        return zone_df["stop_id"].iloc[0]

    prev = (
        route_stops
        .set_index("stop_id")
        .loc[previous_stop]
    )

    best_stop = None
    best_dist = np.inf

    for _, row in zone_df.iterrows():

        d = np.sqrt(
            (row["lat"] - prev["lat"]) ** 2
            +
            (row["lng"] - prev["lng"]) ** 2
        )

        if d < best_dist:

            best_dist = d
            best_stop = row["stop_id"]

    return best_stop

def predict_sequence(route_df, start_zone):

    remaining = set(
        route_df.zone_from.unique()
    )

    sequence = [start_zone]

    remaining.remove(start_zone)

    current = start_zone

    while remaining:

        candidates = route_df[
            (route_df.zone_from == current)
            &
            (route_df.zone_to.isin(remaining))
        ]

        if len(candidates) == 0:
            break

        nxt = (
            candidates
            .sort_values(
                "score",
                ascending=False
            )
            .iloc[0]["zone_to"]
        )

        sequence.append(nxt)

        remaining.remove(nxt)

        current = nxt

    return sequence



def predict_zone_sequence(
    route_df,
    start_zone
):

    route_df = route_df.copy()

    X = preprocess.transform(
        route_df[features]
    )

    route_df["score"] = (
        ranker.predict(X)
    )

    return predict_sequence(
        route_df,
        start_zone
    )


def predict_zone_sequence_tsp_XG(
    transition_df,
    start_zone
):

    transition_df = transition_df.copy()

    X = preprocess.transform(
        transition_df[features]
    )

    transition_df["score"] = (
        ranker.predict(X)
    )

    zones = sorted(
        transition_df["zone_from"].unique()
    )

    # ------------------------------------------
    # PURE XGBRANKER COST
    # higher score => lower cost
    # ------------------------------------------

    transition_df["cost"] = (
        -transition_df["score"]
    )

    # ------------------------------------------
    # COST MATRIX
    # ------------------------------------------

    C = pd.DataFrame(
        np.inf,
        index=zones,
        columns=zones
    )

    for _, row in transition_df.iterrows():

        C.loc[
            row["zone_from"],
            row["zone_to"]
        ] = row["cost"]

    # ------------------------------------------
    # OPEN HAMILTONIAN PATH
    # ------------------------------------------

    n = len(zones)

    model = LpProblem(
        "ZonePath",
        LpMinimize
    )

    x = {}

    for i in zones:
        for j in zones:

            if i != j:

                x[i, j] = LpVariable(
                    f"x_{i}_{j}",
                    cat="Binary"
                )

    model += lpSum(
        C.loc[i, j] * x[i, j]
        for i in zones
        for j in zones
        if i != j
    )

    model += lpSum(
        x[start_zone, j]
        for j in zones
        if j != start_zone
    ) == 1

    model += lpSum(
        x[i, start_zone]
        for i in zones
        if i != start_zone
    ) == 0

    for k in zones:

        if k == start_zone:
            continue

        model += lpSum(
            x[i, k]
            for i in zones
            if i != k
        ) <= 1

        model += lpSum(
            x[k, j]
            for j in zones
            if j != k
        ) <= 1

    model += lpSum(
        x[i, j]
        for i in zones
        for j in zones
        if i != j
    ) == n - 1

    u = {
        z: LpVariable(
            f"u_{idx}",
            lowBound=0,
            upBound=n
        )
        for idx, z in enumerate(zones)
    }

    for i in zones:
        for j in zones:

            if (
                i != j
                and i != start_zone
                and j != start_zone
            ):

                model += (
                    u[i]
                    - u[j]
                    + n * x[i, j]
                    <= n - 1
                )

    model.solve(
        PULP_CBC_CMD(msg=False)
    )

    successor = {}

    for i in zones:
        for j in zones:

            if (
                i != j
                and value(x[i, j]) > 0.5
            ):
                successor[i] = j

    path = [start_zone]

    current = start_zone

    while current in successor:

        current = successor[current]

        if current in path:
            break

        path.append(current)

    return path

#########################################route reconstruction algorithms########

def predict_route2(
        route_stops,

        T,

        start_zone):

    # ----------------------------------
    # zone transition prediction
    # ----------------------------------

    transition_df = build_zone_transition_df(
        route_stops,
        T
    )

    zone_sequence = predict_zone_sequence(
        transition_df,


        start_zone
    )

    # ----------------------------------
    # depot / no-zone stops
    # ----------------------------------

    depot_stops = (
        route_stops[
            route_stops["zone_id"].isna()
        ]
        .sort_values("actual_sequence")
        ["stop_id"]
        .tolist()
    )

    final_route = depot_stops.copy()

    previous_stop = (
        depot_stops[-1]
        if len(depot_stops) > 0
        else None
    )

    # ----------------------------------
    # solve each zone
    # ----------------------------------

    for zone in zone_sequence:

        zone_df = (
            route_stops[
                route_stops["zone_id"] == zone
            ]
            .copy()
        )

        if len(zone_df) == 0:
            continue

        if previous_stop is None:

            stop_seq = solve_zone_stops2(
                zone_df
            )

        else:

            entry_stop = find_best_entry_stop(
                zone_df,
                previous_stop,
                route_stops
            )

            stop_seq = solve_zone_stops2(
                zone_df,
                start_stop=entry_stop
            )

        final_route.extend(
            stop_seq
        )

        previous_stop = stop_seq[-1]

    return final_route









def predict_route3(
        route_stops,

        T,

        start_zone):

    transition_df = (
        build_zone_transition_df(
            route_stops,
            T
        )
    )

    zone_sequence = (
        predict_zone_sequence_tsp(
            transition_df,


            start_zone
        )
    )

    depot_stops = (
        route_stops[
            route_stops["zone_id"].isna()
        ]
        .sort_values("actual_sequence")
        ["stop_id"]
        .tolist()
    )

    final_route = depot_stops.copy()

    previous_stop = (
        depot_stops[-1]
        if len(depot_stops) > 0
        else None
    )

    for zone in zone_sequence:

        zone_df = (
            route_stops[
                route_stops["zone_id"]
                == zone
            ]
            .copy()
        )

        if len(zone_df) == 0:
            continue

        if previous_stop is None:

            stop_seq = solve_zone_stops2(
                zone_df
            )

        else:

            entry_stop = (
                find_best_entry_stop(
                    zone_df,
                    previous_stop,
                    route_stops
                )
            )

            stop_seq = solve_zone_stops2(
                zone_df,
                start_stop=entry_stop
            )

        final_route.extend(
            stop_seq
        )

        previous_stop = stop_seq[-1]

    return final_route


def predict_route13(
        route_stops,
        route_tt,
        T,

        start_zone):

    # --------------------------------------------------
    # ZONE SEQUENCE
    # --------------------------------------------------

    transition_df = (
        build_zone_transition_df(
            route_stops,
            T
        )
    )

    zone_sequence = (
        predict_zone_sequence_tsp(
            transition_df,


            start_zone
        )
    )

    # --------------------------------------------------
    # DEPOT
    # --------------------------------------------------

    depot_stops = (
        route_stops[
            route_stops["zone_id"].isna()
        ]
        .sort_values(
            "actual_sequence"
        )
        ["stop_id"]
        .tolist()
    )

    final_route = depot_stops.copy()

    previous_stop = (
        depot_stops[-1]
        if len(depot_stops) > 0
        else None
    )

    route_id = (
        route_stops["route_id"]
        .iloc[0]
    )

    # --------------------------------------------------
    # PROCESS ZONES
    # --------------------------------------------------

    for i, zone in enumerate(
            zone_sequence):

        zone_df = (
            route_stops[
                route_stops["zone_id"]
                == zone
            ]
            .copy()
        )

        if len(zone_df) == 0:
            continue

        # ----------------------------------------------
        # TARGET STOP
        # ----------------------------------------------

        if i == (
                len(zone_sequence) - 1):

            target_stop = (
                depot_stops[0]
                if len(depot_stops) > 0
                else zone_df["stop_id"].iloc[0]
            )

        else:

            next_zone = (
                zone_sequence[i + 1]
            )

            next_zone_df = (
                route_stops[
                    route_stops["zone_id"]
                    == next_zone
                ]
            )

            target_stop = (
                get_zone_representative_stop(
                    next_zone_df
                )
            )

        # ----------------------------------------------
        # FIRST ENTRY
        # ----------------------------------------------

        if previous_stop is None:

            previous_stop = (
                get_zone_representative_stop(
                    zone_df
                )
            )

        # ----------------------------------------------
        # EXACT OTSP
        # ----------------------------------------------

        stop_seq = (
            solve_zone_maragno_exact(
                zone_df=zone_df,
                previous_stop=previous_stop,
                target_stop=target_stop,
                route_tt=route_tt
            )
        )

        # ----------------------------------------------
        # TIMEOUT / INFEASIBLE
        # ----------------------------------------------

        if (
            stop_seq is None
            or len(stop_seq) == 0
        ):

            print(
                f"TIMEOUT ROUTE={route_id} "
                f"ZONE={zone}"
            )

            return None

        # ----------------------------------------------
        # APPEND
        # ----------------------------------------------

        final_route.extend(
            stop_seq
        )

        previous_stop = (
            stop_seq[-1]
        )

    # --------------------------------------------------
    # STRICT VALIDATION
    # --------------------------------------------------

    expected = set(
        route_stops["stop_id"]
    )

    produced = set(
        final_route
    )

    if expected != produced:
        return None

    if len(final_route) != len(expected):
        return None

    return final_route





def predict_zone_sequence_beam(
    transition_df,
    start_zone,
    beam_width=5
):
    transition_df = transition_df.copy()

    X = preprocess.transform(
        transition_df[features]
    )

    transition_df["score"] = (
        ranker.predict(X)
    )

    all_zones = set(
        transition_df["zone_from"].unique()
    )

    beam = [(
        [start_zone],   # path
        0.0             # cumulative score
    )]

    while True:

        new_beam = []

        expanded = False

        for path, total_score in beam:

            current = path[-1]

            remaining = (
                all_zones
                - set(path)
            )

            if len(remaining) == 0:

                new_beam.append(
                    (path, total_score)
                )
                continue

            expanded = True

            candidates = transition_df[
                (transition_df["zone_from"] == current)
                &
                (transition_df["zone_to"].isin(remaining))
            ]

            for _, row in candidates.iterrows():

                new_path = (
                    path +
                    [row["zone_to"]]
                )

                new_score = (
                    total_score
                    +
                    row["score"]
                )

                new_beam.append(
                    (new_path, new_score)
                )

        if not expanded:
            break

        new_beam = sorted(
            new_beam,
            key=lambda x: x[1],
            reverse=True
        )

        beam = new_beam[:beam_width]

    best_path = max(
        beam,
        key=lambda x: x[1]
    )[0]

    return best_path



###################################

def predict_route14_new(
        route_stops,
        route_tt,
        T,

        start_zone,
        otsp_threshold=8):

    transition_df = (
        build_zone_transition_df(
            route_stops,
            T
        )
    )

    zone_sequence = (
        predict_zone_sequence_tsp(
            transition_df,


            start_zone
        )
    )

    depot_stops = (
        route_stops[
            route_stops["zone_id"].isna()
        ]
        .sort_values("actual_sequence")
        ["stop_id"]
        .tolist()
    )

    final_route = depot_stops.copy()

    previous_stop = (
        depot_stops[-1]
        if len(depot_stops) > 0
        else None
    )

    route_id = (
        route_stops["route_id"]
        .iloc[0]
    )

    for i, zone in enumerate(zone_sequence):

        zone_df = (
            route_stops[
                route_stops["zone_id"] == zone
            ]
            .copy()
        )

        if len(zone_df) == 0:
            continue

        # --------------------------------------------------
        # TARGET STOP
        # --------------------------------------------------

        if i == len(zone_sequence) - 1:

            target_stop = (
                depot_stops[0]
                if len(depot_stops) > 0
                else zone_df["stop_id"].iloc[0]
            )

        else:

            next_zone = zone_sequence[i + 1]

            next_zone_df = (
                route_stops[
                    route_stops["zone_id"] == next_zone
                ]
            )

            target_stop = (
                get_zone_representative_stop(
                    next_zone_df
                )
            )

        # --------------------------------------------------
        # FIRST ENTRY
        # --------------------------------------------------

        if previous_stop is None:

            previous_stop = (
                get_zone_representative_stop(
                    zone_df
                )
            )

        # --------------------------------------------------
        # HYBRID SOLVER
        # --------------------------------------------------

        zone_size = len(zone_df)

        if zone_size <= otsp_threshold:

            # SAME EXACT OTSP USED BY ROUTE13

            stop_seq = (
                solve_zone_maragno_exact(
                    zone_df=zone_df,
                    previous_stop=previous_stop,
                    target_stop=target_stop,
                    route_tt=route_tt
                )
            )

        else:

            # OR-TOOLS APPROXIMATION

            stop_seq = (
                solve_zone_maragno_ortools(
                    zone_df=zone_df,
                    previous_stop=previous_stop,
                    target_stop=target_stop,
                    route_tt=route_tt
                )
            )

        # --------------------------------------------------
        # HARD FAILURE
        # --------------------------------------------------

        if (
            stop_seq is None
            or len(stop_seq) == 0
        ):

            return None

        final_route.extend(
            stop_seq
        )

        previous_stop = (
            stop_seq[-1]
        )

    # --------------------------------------------------
    # STRICT VALIDATION
    # --------------------------------------------------

    expected = set(
        route_stops["stop_id"]
    )

    produced = set(
        final_route
    )

    if expected != produced:

        return None

    if len(final_route) != len(expected):

        return None

    return final_route


##################################

def predict_route15(
    route_stops,
    route_tt,
    T,
    start_zone,
    otsp_threshold=8,
    beam_width=5
):

    # --------------------------------------------------
    # BUILD TRANSITIONS
    # --------------------------------------------------

    transition_df = build_zone_transition_df(
        route_stops,
        T
    )

    # --------------------------------------------------
    # XGBRANKER + BEAM SEARCH
    # --------------------------------------------------

    zone_sequence = predict_zone_sequence_beam(
        transition_df,
        start_zone,
        beam_width=beam_width
    )

    # --------------------------------------------------
    # DEPOT
    # --------------------------------------------------

    depot_stops = (
        route_stops[
            route_stops["zone_id"].isna()
        ]
        .sort_values("actual_sequence")
        ["stop_id"]
        .tolist()
    )

    final_route = depot_stops.copy()

    previous_stop = (
        depot_stops[-1]
        if len(depot_stops) > 0
        else None
    )

    route_id = (
        route_stops["route_id"]
        .iloc[0]
    )

    # --------------------------------------------------
    # PROCESS ZONES
    # --------------------------------------------------

    for i, zone in enumerate(zone_sequence):

        zone_df = (
            route_stops[
                route_stops["zone_id"] == zone
            ]
            .copy()
        )

        if len(zone_df) == 0:
            continue

        # --------------------------------------------------
        # TARGET STOP
        # --------------------------------------------------

        if i == len(zone_sequence) - 1:

            target_stop = (
                depot_stops[0]
                if len(depot_stops) > 0
                else zone_df["stop_id"].iloc[0]
            )

        else:

            next_zone = zone_sequence[i + 1]

            next_zone_df = (
                route_stops[
                    route_stops["zone_id"] == next_zone
                ]
            )

            target_stop = (
                get_zone_representative_stop(
                    next_zone_df
                )
            )

        # --------------------------------------------------
        # FIRST ENTRY
        # --------------------------------------------------

        if previous_stop is None:

            previous_stop = (
                get_zone_representative_stop(
                    zone_df
                )
            )

        # --------------------------------------------------
        # HYBRID OTSP
        # --------------------------------------------------

        zone_size = len(zone_df)

        if zone_size <= otsp_threshold:

            stop_seq = (
                solve_zone_maragno_exact(
                    zone_df=zone_df,
                    previous_stop=previous_stop,
                    target_stop=target_stop,
                    route_tt=route_tt
                )
            )

        else:

            stop_seq = (
                solve_zone_maragno_ortools(
                    zone_df=zone_df,
                    previous_stop=previous_stop,
                    target_stop=target_stop,
                    route_tt=route_tt
                )
            )

        # --------------------------------------------------
        # FAILURE
        # --------------------------------------------------

        if (
            stop_seq is None
            or len(stop_seq) == 0
        ):

            print(
                f"FAILED ROUTE={route_id} "
                f"ZONE={zone}"
            )

            return None

        # --------------------------------------------------
        # APPEND
        # --------------------------------------------------

        final_route.extend(
            stop_seq
        )

        previous_stop = (
            stop_seq[-1]
        )

    # --------------------------------------------------
    # STRICT VALIDATION
    # --------------------------------------------------

    expected = set(
        route_stops["stop_id"]
    )

    produced = set(
        final_route
    )

    if expected != produced:

        print(
            f"INVALID ROUTE={route_id}: "
            f"missing stops"
        )

        return None

    if len(final_route) != len(expected):

        print(
            f"INVALID ROUTE={route_id}: "
            f"duplicate stops"
        )

        return None

    return final_route