"""Use the prior freeze's full-suite order for the order-sensitive MLX pool test."""


def pytest_collection_modifyitems(items):
    items.sort(key=lambda item: not item.nodeid.endswith(
        "test_five_distributed_rounds_match_sequential_decode[six-targets]"
    ))
