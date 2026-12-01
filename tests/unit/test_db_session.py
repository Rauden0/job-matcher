from jobmatcher.db.session import get_engine


def test_engine_hides_statement_parameters_from_errors() -> None:
    get_engine.cache_clear()
    try:
        assert get_engine().sync_engine.hide_parameters is True
    finally:
        get_engine.cache_clear()
