import pytest
from conftest import FAKE_TOKEN, SPACE_ENV

from gateway.config import ConfigError, load_settings


@pytest.mark.parametrize("env", [{}, {"FRAMELENS_BACKEND": "prod"}, {"HF_TOKEN": "x"}])
def test_backend_must_be_chosen_explicitly(env):
    with pytest.raises(ConfigError):
        load_settings(env)


def test_mock_is_refused_on_render():
    with pytest.raises(ConfigError, match="Render"):
        load_settings({"FRAMELENS_BACKEND": "mock", "RENDER": "true"})


def test_mock_setting_cannot_leak_into_space_mode():
    with pytest.raises(ConfigError, match="MOCK_MODE"):
        load_settings({**SPACE_ENV, "FRAMELENS_MOCK_MODE": "ok"})


@pytest.mark.parametrize("missing", ["HF_TOKEN", "FRAMELENS_MODEL_VERSION"])
def test_space_mode_requires_token_and_version(missing):
    env = {k: v for k, v in SPACE_ENV.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        load_settings(env)


@pytest.mark.parametrize("space_id", ["https://evil.example", "a/b/c", "noslash"])
def test_space_id_cannot_point_elsewhere(space_id):
    with pytest.raises(ConfigError):
        load_settings({**SPACE_ENV, "FRAMELENS_SPACE_ID": space_id})


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "abc"])
def test_bad_numbers_are_refused(value):
    with pytest.raises(ConfigError):
        load_settings({**SPACE_ENV, "FRAMELENS_UPSTREAM_TIMEOUT_S": value})


def test_token_is_not_printed(space_settings):
    assert space_settings.hf_token == FAKE_TOKEN
    assert FAKE_TOKEN not in repr(space_settings)
    assert FAKE_TOKEN not in str(space_settings)


def test_mock_mode_drops_the_token():
    settings = load_settings({"FRAMELENS_BACKEND": "mock", "HF_TOKEN": "x"})
    assert settings.hf_token is None
