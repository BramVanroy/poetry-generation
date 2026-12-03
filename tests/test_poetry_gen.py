import poetry_gen


def test_version_is_set() -> None:
    assert poetry_gen.__version__ not in ("", "unknown")
