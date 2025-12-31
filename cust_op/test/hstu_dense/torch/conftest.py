# conftest.py
import pytest

def pytest_addoption(parser):
    parser.addoption(
        "--seq-case",
        choices=["short", "long", "all"],
        default="all",
        help="Which HSTU seq length case to run: short / long / all.",
    )
    parser.addoption(
        "--hstu-seed",
        type=int,
        default=1234,
        help="Random seed for HSTU paged tests.",
    )
    parser.addoption(
        "--hstu-accuracy",
        action="store_true",
        default=False,
        help="Enable golden comparison for HSTU paged attention tests.",
    )

@pytest.fixture(scope="session")
def seq_case(request):
    return request.config.getoption("--seq-case")

@pytest.fixture(scope="session")
def hstu_seed(request):
    return request.config.getoption("--hstu-seed")

@pytest.fixture(scope="session")
def hstu_accuracy(request):
    return request.config.getoption("--hstu-accuracy")

