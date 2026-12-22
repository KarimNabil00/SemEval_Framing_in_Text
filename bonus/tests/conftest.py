import pytest

from gateway.config import load_settings
from gateway.labels import LABELS

FAKE_TOKEN = "test-token-not-real"
SPACE_ENV = {
    "FRAMELENS_BACKEND": "space",
    "HF_TOKEN": FAKE_TOKEN,
    "FRAMELENS_MODEL_VERSION": "v1",
}


@pytest.fixture
def mock_settings():
    return load_settings({"FRAMELENS_BACKEND": "mock"})


@pytest.fixture
def space_settings():
    return load_settings(SPACE_ENV)


def make_reply(*chosen: str) -> dict:
    predictions = {
        label: {
            "probability": 0.9 if label in chosen else 0.1,
            "threshold": 0.5,
            "predicted": label in chosen,
        }
        for label in LABELS
    }
    names = [label for label in LABELS if label in chosen]
    return {
        "predicted_labels": names,
        "number_of_predicted_labels": len(names),
        "predictions": predictions,
    }
