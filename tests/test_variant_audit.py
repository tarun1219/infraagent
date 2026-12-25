from scripts.variant_audit import run


def test_deterministic_negative_fixtures_are_rejected():
    result = run()
    assert result["n"] == 150
    assert result["rejected"] == 150
    assert result["all_negative_fixtures_rejected"]
