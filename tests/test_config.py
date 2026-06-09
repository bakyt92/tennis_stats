from tennis_stats.config import COURT


def test_court_half_extents():
    assert COURT.half_length == 11.885          # 23.77 / 2
    assert round(COURT.singles_half_width, 3) == 4.115   # 8.23 / 2
    assert round(COURT.doubles_half_width, 3) == 5.485   # 10.97 / 2
    assert COURT.service_line_from_net == 6.40
