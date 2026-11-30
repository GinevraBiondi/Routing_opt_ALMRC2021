import numpy as np






def stop_edge_accuracy(
        true_seq,
        pred_seq
):

    true_edges = set(
        zip(
            true_seq[:-1],
            true_seq[1:]
        )
    )

    pred_edges = set(
        zip(
            pred_seq[:-1],
            pred_seq[1:]
        )
    )

    if len(true_edges) == 0:
        return np.nan

    return (
        len(
            true_edges.intersection(
                pred_edges
            )
        )
        /
        len(true_edges)
    )

def positional_accuracy(true_seq, pred_seq, k=1):

    true_pos = {
        stop: i
        for i, stop in enumerate(true_seq)
    }

    correct = 0

    for i, stop in enumerate(pred_seq):

        if stop not in true_pos:
            continue

        if abs(i - true_pos[stop]) <= k:
            correct += 1

    return correct / len(true_seq)


def zone_edge_accuracy(
        route_stops,
        pred_seq):

    stop_to_zone = (
        route_stops
        .set_index("stop_id")
        ["zone_id"]
        .to_dict()
    )

    true_seq = (
        route_stops
        .sort_values("actual_sequence")
        ["stop_id"]
        .tolist()
    )

    true_zones = []

    for stop in true_seq:

        zone = stop_to_zone.get(stop)

        if (
            len(true_zones) == 0
            or
            zone != true_zones[-1]
        ):
            true_zones.append(zone)

    pred_zones = []

    for stop in pred_seq:

        zone = stop_to_zone.get(stop)

        if (
            len(pred_zones) == 0
            or
            zone != pred_zones[-1]
        ):
            pred_zones.append(zone)

    true_edges = set(
        zip(
            true_zones[:-1],
            true_zones[1:]
        )
    )

    pred_edges = set(
        zip(
            pred_zones[:-1],
            pred_zones[1:]
        )
    )

    if len(true_edges) == 0:
        return np.nan

    return (
        len(
            true_edges.intersection(
                pred_edges
            )
        )
        /
        len(true_edges)
    )



def sequence_deviation(true_seq, pred_seq):

    true_pos = {
        stop: i
        for i, stop in enumerate(true_seq)
    }

    errors = []

    for i, stop in enumerate(pred_seq):

        if stop not in true_pos:
            continue

        errors.append(
            abs(i - true_pos[stop])
        )

    return np.mean(errors)











def normalized_sequence_deviation(true_seq, pred_seq):

    n = len(true_seq)

    return (
        sequence_deviation(true_seq, pred_seq)
        / (n - 1)
    )