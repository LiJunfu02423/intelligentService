from scripts.select_stratified_benchmark_sample import select_stratified_cases


def _case(case_id: str, route: str) -> dict:
    return {"case_id": case_id, "expected": {"route": route}}


def test_select_stratified_cases_preserves_route_proportions_and_is_deterministic():
    cases = [
        *[_case(f"after_{index:03d}", "after_sales") for index in range(5)],
        *[_case(f"qa_{index:03d}", "product_qa") for index in range(3)],
        *[_case(f"recommend_{index:03d}", "product_recommendation") for index in range(2)],
    ]

    selected, quotas = select_stratified_cases(cases, target_size=5)

    assert quotas == {"after_sales": 3, "product_qa": 1, "product_recommendation": 1}
    assert [item["case_id"] for item in selected] == ["after_000", "after_001", "after_003", "qa_000", "recommend_000"]


def test_select_stratified_cases_rejects_oversized_target():
    cases = [_case("case_001", "product_qa")]

    try:
        select_stratified_cases(cases, target_size=2)
    except ValueError as exc:
        assert "target_size" in str(exc)
    else:
        raise AssertionError("expected target_size validation error")
