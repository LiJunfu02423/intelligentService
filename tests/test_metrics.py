from evaluation.metrics import percentile, route_accuracy, slot_f1


def test_metrics_compute_route_slot_and_percentile():
    assert route_accuracy(["a", "b"], ["a", "x"]) == 0.5

    precision, recall, f1 = slot_f1(
        [{"budget": "1000"}, {"brand": "Wilson"}],
        [{"budget": "1000"}, {"brand": "Head"}],
    )

    assert precision == 0.5
    assert recall == 0.5
    assert f1 == 0.5
    assert percentile([10, 20, 30, 40], 50) == 25
