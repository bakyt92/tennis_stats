import tennis_stats


def test_package_has_version():
    assert isinstance(tennis_stats.__version__, str)
    assert tennis_stats.__version__
