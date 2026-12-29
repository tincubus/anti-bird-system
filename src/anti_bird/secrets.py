"""Environment and .env credential loaders that keep secrets out of YAML and logs."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

_TAPO_USERNAME_VAR = "TAPO_USERNAME"
_TAPO_PASSWORD_VAR = "TAPO_PASSWORD"


class MissingCredentialError(ValueError):
    """Raised when required environment credentials are absent or blank."""


@dataclass(frozen=True)
class TapoCredentials:
    """TP-Link Tapo local-LAN authentication credentials."""

    username: str
    password: str = field(repr=False)


def _read_required_env(
    source: Mapping[str, str | None],
    var_names: tuple[str, ...],
) -> dict[str, str]:
    values: dict[str, str] = {}
    missing: list[str] = []
    for name in var_names:
        raw = source.get(name)
        cleaned = raw.strip() if isinstance(raw, str) else ""
        if not cleaned:
            missing.append(name)
        else:
            values[name] = cleaned
    if missing:
        names = ", ".join(missing)
        raise MissingCredentialError(
            f"Missing required credential environment variable(s): {names}."
        )
    return values


def _resolve_env_source(
    *,
    env_file: Path | None,
    environ: Mapping[str, str] | None,
) -> Mapping[str, str | None]:
    if env_file is not None and not env_file.is_file():
        raise FileNotFoundError(f"Environment file not found: {env_file}")

    if environ is not None:
        if env_file is None:
            return environ
        file_values = dotenv_values(dotenv_path=env_file)
        return {**file_values, **environ}

    load_dotenv(dotenv_path=env_file, override=False)
    return os.environ


def load_tapo_credentials(
    *,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> TapoCredentials:
    """Load Tapo local-auth credentials from environment variables and optional .env file.

    When `environ` is provided, reads exclusively from `environ` (plus `env_file` if
    explicitly passed) without mutating global `os.environ`.
    """
    source = _resolve_env_source(env_file=env_file, environ=environ)
    values = _read_required_env(source, (_TAPO_USERNAME_VAR, _TAPO_PASSWORD_VAR))
    return TapoCredentials(
        username=values[_TAPO_USERNAME_VAR],
        password=values[_TAPO_PASSWORD_VAR],
    )
