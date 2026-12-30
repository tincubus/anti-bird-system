"""Environment and .env credential loaders that keep secrets out of YAML and logs."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote_plus, urlsplit

from dotenv import dotenv_values, find_dotenv

from anti_bird.config import CameraConfig

_TAPO_USERNAME_VAR = "TAPO_USERNAME"
_TAPO_PASSWORD_VAR = "TAPO_PASSWORD"
_RTSP_URL_VAR = "RTSP_URL"
_RTSP_USERNAME_VAR = "RTSP_USERNAME"
_RTSP_PASSWORD_VAR = "RTSP_PASSWORD"
_ALLOWED_RTSP_SCHEMES = frozenset({"rtsp", "rtsps"})
_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pass",
        "pwd",
        "user",
        "username",
        "auth",
        "authorization",
        "token",
        "access_token",
        "api_key",
        "apikey",
        "secret",
        "sid",
        "sessionid",
        "sig",
    }
)
_SCHEME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_QUERY_DELIMITER_PATTERN = re.compile(r"([&;])")
_AUTHORITY_STOP_CHARS = ("/", "?", "#")


class MissingCredentialError(ValueError):
    """Raised when required environment credentials are absent or blank."""


@dataclass(frozen=True)
class TapoCredentials:
    """TP-Link Tapo local-LAN authentication credentials."""

    username: str
    password: str = field(repr=False)


@dataclass(frozen=True)
class RtspEndpoint:
    """Resolved RTSP endpoint keeping raw credentials out of repr() and str()."""

    url: str = field(repr=False)
    redacted_url: str

    def __str__(self) -> str:
        return self.redacted_url


def _split_url_parts(raw_url: str) -> tuple[str, str | None, str, int | None, str] | None:
    """Split URL into (scheme, userinfo, hostport, port, suffix) or return None if unsafe."""
    if "://" not in raw_url:
        return None
    scheme, rest = raw_url.split("://", 1)
    if not _SCHEME_PATTERN.fullmatch(scheme):
        return None
    scheme_lower = scheme.lower()
    stop_indices = [idx for ch in _AUTHORITY_STOP_CHARS if (idx := rest.find(ch)) != -1]
    split_at = min(stop_indices) if stop_indices else len(rest)
    authority, suffix = rest[:split_at], rest[split_at:]
    # Fail closed if '@' appears after '/', '?', or '#' (unencoded delimiter inside userinfo).
    if "@" in suffix:
        return None
    if "@" in authority:
        userinfo, hostport = authority.rsplit("@", 1)
    else:
        userinfo, hostport = None, authority
    if not hostport or any(ch.isspace() for ch in hostport):
        return None
    try:
        parsed = urlsplit(f"{scheme_lower}://{hostport}")
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not hostname:
        return None
    return scheme_lower, userinfo, hostport, port, suffix


def _redact_query_string(query: str) -> str:
    if not query:
        return query
    parts = _QUERY_DELIMITER_PATTERN.split(query)
    redacted_parts: list[str] = []
    for index, token in enumerate(parts):
        if index % 2 == 1:
            redacted_parts.append(token)
            continue
        if "=" in token:
            key, _ = token.split("=", 1)
            if unquote_plus(key).strip().lower() in _SENSITIVE_QUERY_KEYS:
                redacted_parts.append(f"{key}=***")
                continue
        redacted_parts.append(token)
    return "".join(redacted_parts)


def redact_url(url: str) -> str:
    """Strip userinfo, sensitive query/matrix parameter values, and fragments safely."""
    cleaned = url.strip()
    parts = _split_url_parts(cleaned)
    if parts is None:
        if "://" in cleaned:
            scheme = cleaned.split("://", 1)[0]
            if _SCHEME_PATTERN.fullmatch(scheme):
                return f"{scheme.lower()}://<redacted>"
        return "<redacted>"

    scheme, userinfo, hostport, _port, suffix = parts
    if userinfo is None:
        redacted_userinfo = ""
    elif ":" in userinfo:
        redacted_userinfo = "***:***@"
    else:
        redacted_userinfo = "***@"

    path_and_query, hash_sep, fragment = suffix.partition("#")
    path, query_sep, query = path_and_query.partition("?")
    path_base, path_sep, path_params = path.partition(";")
    redacted_path_params = _redact_query_string(path_params) if path_sep else ""
    redacted_query = _redact_query_string(query) if query_sep else ""
    redacted_fragment = f"{hash_sep}***" if fragment else ""
    redacted_suffix = (
        f"{path_base}{path_sep}{redacted_path_params}"
        f"{query_sep}{redacted_query}{redacted_fragment}"
    )
    return f"{scheme}://{redacted_userinfo}{hostport}{redacted_suffix}"


_EMBEDDED_URL_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>]+")
_TRAILING_URL_PUNCTUATION = ".,;:!?)]}"


def redact_urls_in_text(text: str) -> str:
    """Redact credentials and sensitive query/fragment values in any URL embedded in text."""

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        core = raw.rstrip(_TRAILING_URL_PUNCTUATION)
        trailing = raw[len(core) :]
        return f"{redact_url(core)}{trailing}"

    return _EMBEDDED_URL_PATTERN.sub(_replace, text)


def _format_url_host(host: str) -> str:
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        return f"[{host}]"
    return host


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


def _read_merged_env(
    *,
    env_file: Path | None,
    environ: Mapping[str, str] | None,
) -> Mapping[str, str | None]:
    file_values: dict[str, str | None] = {}
    if env_file is not None:
        resolved = env_file.expanduser()
        if not resolved.is_file():
            raise FileNotFoundError(f"Environment file not found: {resolved}")
        file_values = dotenv_values(dotenv_path=resolved, interpolate=False)
    elif environ is None:
        found = find_dotenv(usecwd=True)
        if found:
            file_values = dotenv_values(dotenv_path=Path(found), interpolate=False)

    active_environ: Mapping[str, str] = os.environ if environ is None else environ
    return {**file_values, **active_environ}


def load_tapo_credentials(
    *,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> TapoCredentials:
    """Load Tapo local-auth credentials from environment variables and optional .env file.

    Reads `.env` with `interpolate=False` and merges it beneath `os.environ` (or the
    supplied `environ` mapping) without mutating global `os.environ`. When `env_file`
    is omitted and `environ` is None, searches for `.env` starting from the current
    working directory.
    """
    source = _read_merged_env(env_file=env_file, environ=environ)
    values = _read_required_env(source, (_TAPO_USERNAME_VAR, _TAPO_PASSWORD_VAR))
    return TapoCredentials(
        username=values[_TAPO_USERNAME_VAR],
        password=values[_TAPO_PASSWORD_VAR],
    )


def load_rtsp_endpoint(
    camera: CameraConfig,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> RtspEndpoint:
    """Resolve the RTSP endpoint from environment variables and optional .env file.

    Prefers `RTSP_URL` when set and non-blank; otherwise requires `camera.host` plus
    `RTSP_USERNAME` and `RTSP_PASSWORD` and percent-encodes credentials safely.
    """
    source = _read_merged_env(env_file=env_file, environ=environ)
    raw_url = source.get(_RTSP_URL_VAR)
    cleaned_url = raw_url.strip() if isinstance(raw_url, str) else ""
    if cleaned_url:
        if any(ch.isspace() or ch in "'\"<>" for ch in cleaned_url):
            raise ValueError(
                "Invalid RTSP_URL: unencoded whitespace, quotes, or angle brackets are not "
                "allowed; percent-encode special characters or use RTSP_USERNAME/RTSP_PASSWORD."
            ) from None
        parts = _split_url_parts(cleaned_url)
        if parts is None:
            raise ValueError(
                "Invalid RTSP_URL: expected an rtsp:// or rtsps:// URL with a valid host and port."
            ) from None
        scheme, _userinfo, _hostport, parsed_port, _suffix = parts
        if scheme not in _ALLOWED_RTSP_SCHEMES:
            raise ValueError("Invalid RTSP_URL: scheme must be rtsp or rtsps.") from None
        if parsed_port is not None and not (1 <= parsed_port <= 65535):
            raise ValueError("Invalid RTSP_URL: port must be between 1 and 65535.") from None
        return RtspEndpoint(url=cleaned_url, redacted_url=redact_url(cleaned_url))

    if camera.host is None:
        raise ValueError("camera.host must be configured when RTSP_URL is not set.")

    values = _read_required_env(source, (_RTSP_USERNAME_VAR, _RTSP_PASSWORD_VAR))
    encoded_user = quote(values[_RTSP_USERNAME_VAR], safe="")
    encoded_pass = quote(values[_RTSP_PASSWORD_VAR], safe="")
    formatted_host = _format_url_host(camera.host)
    stream_path = camera.stream_path.lstrip("/")
    url = f"rtsp://{encoded_user}:{encoded_pass}@{formatted_host}:{camera.port}/{stream_path}"
    redacted = f"rtsp://***:***@{formatted_host}:{camera.port}/{stream_path}"
    return RtspEndpoint(url=url, redacted_url=redacted)
