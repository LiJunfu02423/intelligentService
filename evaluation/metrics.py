from __future__ import annotations


def route_accuracy(expected: list[str], actual: list[str]) -> float:
    if not expected:
        return 0.0
    return sum(1 for left, right in zip(expected, actual) if left == right) / len(expected)


def slot_f1(expected: list[dict], actual: list[dict]) -> tuple[float, float, float]:
    true_positive = 0
    predicted = 0
    required = 0
    for exp, act in zip(expected, actual):
        required += len(exp)
        predicted += len(act)
        for key, value in exp.items():
            if str(act.get(key)) == str(value):
                true_positive += 1
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / required if required else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


def percentile(values: list[int], p: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    if low == high:
        return ordered[low]
    return int(ordered[low] + (ordered[high] - ordered[low]) * (rank - low))
