"""Mark the long validators `slow` so the fast set can be selected with `-m "not slow"`."""
import pytest

SLOW_MODULES = {
    "test_bound",           # V2, about 50 min
    "test_mdd",             # V-MDD, about 20 min
    "test_twoagent",        # V1, about 17 min
    "test_frontend_oracle", # V-FR, about 12 min
    "test_bound_oracle",    # V-BD, about 20 min alone
    "test_bound_triples",   # about 5 min
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.module.__name__.split(".")[-1] in SLOW_MODULES:
            item.add_marker(pytest.mark.slow)
