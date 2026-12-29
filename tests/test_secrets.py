import os
from pathlib import Path

import pytest

from anti_bird.secrets import MissingCredentialError, TapoCredentials, load_tapo_credentials


def test_tapo_credentials_hide_password_in_repr_and_str() -> None:
    secret = "super-secret-password-123"
    creds = TapoCredentials(username="home@example.com", password=secret)

    assert creds.username == "home@example.com"
    assert creds.password == secret
    assert secret not in repr(creds)
    assert secret not in str(creds)


def test_load_tapo_credentials_from_injected_environ() -> None:
    creds = load_tapo_credentials(
        environ={
            "TAPO_USERNAME": "  user@example.com  ",
            "TAPO_PASSWORD": "  secret-pass  ",
        }
    )

    assert creds.username == "user@example.com"
    assert creds.password == "secret-pass"


def test_load_tapo_credentials_reads_env_file_without_mutating_os_environ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TAPO_USERNAME", raising=False)
    monkeypatch.delenv("TAPO_PASSWORD", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TAPO_USERNAME=env-user@example.com\nTAPO_PASSWORD=env-secret-value\n",
        encoding="utf-8",
    )

    creds = load_tapo_credentials(env_file=env_file, environ={})

    assert creds.username == "env-user@example.com"
    assert creds.password == "env-secret-value"
    assert "TAPO_USERNAME" not in os.environ
    assert "TAPO_PASSWORD" not in os.environ


def test_load_tapo_credentials_prefers_environ_over_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TAPO_USERNAME=file-user\nTAPO_PASSWORD=file-secret\n",
        encoding="utf-8",
    )

    creds = load_tapo_credentials(
        env_file=env_file,
        environ={"TAPO_USERNAME": "override-user", "TAPO_PASSWORD": "override-secret"},
    )

    assert creds.username == "override-user"
    assert creds.password == "override-secret"


def test_load_tapo_credentials_raises_when_missing_or_blank_without_leaking_values() -> None:
    present_secret = "do-not-leak-this-secret"

    with pytest.raises(MissingCredentialError) as missing_both:
        load_tapo_credentials(environ={})
    assert "TAPO_USERNAME" in str(missing_both.value)
    assert "TAPO_PASSWORD" in str(missing_both.value)

    with pytest.raises(MissingCredentialError) as missing_user:
        load_tapo_credentials(environ={"TAPO_USERNAME": "   ", "TAPO_PASSWORD": present_secret})
    assert "TAPO_USERNAME" in str(missing_user.value)
    assert "TAPO_PASSWORD" not in str(missing_user.value)
    assert present_secret not in str(missing_user.value)


def test_load_tapo_credentials_loads_default_os_environ_and_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TAPO_USERNAME", raising=False)
    monkeypatch.delenv("TAPO_PASSWORD", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TAPO_USERNAME=dotenv-user\nTAPO_PASSWORD=dotenv-pass\n",
        encoding="utf-8",
    )

    creds = load_tapo_credentials(env_file=env_file)

    assert creds.username == "dotenv-user"
    assert creds.password == "dotenv-pass"


def test_load_tapo_credentials_raises_for_explicit_missing_env_file(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.env"

    with pytest.raises(FileNotFoundError):
        load_tapo_credentials(env_file=missing, environ={})
