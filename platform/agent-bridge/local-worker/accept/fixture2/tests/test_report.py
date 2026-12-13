from shipcalc.report import cost_table


def test_table():
    assert cost_table([1, 2], "WORLD") == ["1\t6.25", "2\t8.50"]
