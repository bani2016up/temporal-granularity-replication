from importlib.metadata import version

import temporal_granularity


def test_project_is_installed():
    assert temporal_granularity.__file__ is not None
    assert version("temporal-granularity-replication")
