from tennis_stats.geometry import in_singles


def test_center_is_in():
    assert in_singles(0.0, 0.0) is True


def test_point_just_outside_sideline_is_out():
    assert in_singles(4.2, 0.0) is False    # beyond 4.115 singles half-width


def test_point_on_sideline_is_in():
    assert in_singles(4.115, 0.0) is True   # exactly on the singles sideline


def test_point_on_baseline_is_in():
    assert in_singles(0.0, 11.885) is True   # exactly on the line


def test_point_beyond_baseline_is_out():
    assert in_singles(0.0, 12.0) is False
