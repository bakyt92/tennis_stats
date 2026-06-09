from pytest import approx

from tennis_stats.config import COURT


def test_court_half_extents():
    assert COURT.half_length == approx(11.885)        # 23.77 / 2
    assert COURT.singles_half_width == approx(4.115)  # 8.23 / 2
    assert COURT.doubles_half_width == approx(5.485)  # 10.97 / 2
    assert COURT.service_line_from_net == approx(6.40)
