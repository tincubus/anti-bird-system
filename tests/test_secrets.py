import os
from pathlib import Path

import pytest

from anti_bird.config import CameraConfig
from anti_bird.secrets import (
    MissingCredentialError,
    RtspEndpoint,
    TapoCredentials,
    load_rtsp_endpoint,
    load_tapo_credentials,
    redact_url,
)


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


def test_load_tapo_credentials_discovers_cwd_dotenv_without_mutating_os_environ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TAPO_USERNAME", raising=False)
    monkeypatch.delenv("TAPO_PASSWORD", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TAPO_USERNAME=cwd-user\nTAPO_PASSWORD=cwd-pass\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    creds = load_tapo_credentials()

    assert creds.username == "cwd-user"
    assert creds.password == "cwd-pass"
    assert "TAPO_USERNAME" not in os.environ
    assert "TAPO_PASSWORD" not in os.environ


def test_load_tapo_credentials_preserves_literal_dollar_braces_in_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", "/should-not-interpolate")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "TAPO_USERNAME=literal-user\nTAPO_PASSWORD='pw-${HOME}-end'\n",
        encoding="utf-8",
    )

    creds = load_tapo_credentials(env_file=env_file, environ={})

    assert creds.password == "pw-${HOME}-end"


def test_load_tapo_credentials_expands_tilde_in_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    env_file = tmp_path / "tapo.env"
    env_file.write_text(
        "TAPO_USERNAME=tilde-user\nTAPO_PASSWORD=tilde-pass\n",
        encoding="utf-8",
    )

    creds = load_tapo_credentials(env_file=Path("~/tapo.env"), environ={})

    assert creds.username == "tilde-user"
    assert creds.password == "tilde-pass"


def test_load_tapo_credentials_raises_for_explicit_missing_env_file(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.env"

    with pytest.raises(FileNotFoundError):
        load_tapo_credentials(env_file=missing, environ={})


@pytest.mark.parametrize(
    ("raw_url", "expected", "forbidden"),
    [
        (
            "rtsp://camuser:secretpass@192.168.1.25:554/stream2",
            "rtsp://***:***@192.168.1.25:554/stream2",
            ("camuser", "secretpass"),
        ),
        (
            "rtsp://onlyuser@192.168.1.25:554/stream2",
            "rtsp://***@192.168.1.25:554/stream2",
            ("onlyuser",),
        ),
        (
            "rtsp://camuser:p@ss:word@192.168.1.25:554/stream2",
            "rtsp://***:***@192.168.1.25:554/stream2",
            ("camuser", "p@ss", "word"),
        ),
        (
            "rtsp://camuser:p%40ss%3A1%2F2@192.168.1.25:554/stream2",
            "rtsp://***:***@192.168.1.25:554/stream2",
            ("camuser", "p%40ss", "1%2F2"),
        ),
        (
            "rtsp://camuser:pässwörd@[::1]:554/stream2",
            "rtsp://***:***@[::1]:554/stream2",
            ("camuser", "pässwörd"),
        ),
        (
            "rtsps://camuser:sec@[2001:db8::1]:322/stream2?password=qp1&pass=qp2&token=qt3&pwd=qp4&ch=2",
            "rtsps://***:***@[2001:db8::1]:322/stream2?password=***&pass=***&token=***&pwd=***&ch=2",
            ("camuser", "sec", "qp1", "qp2", "qt3", "qp4"),
        ),
        (
            "rtsp://192.168.1.25:554/stream2?PASSWORD=UpperSecret&channel=1",
            "rtsp://192.168.1.25:554/stream2?PASSWORD=***&channel=1",
            ("UpperSecret",),
        ),
        (
            "rtsp://camuser:p@ss:w/rd@192.168.1.25:554/stream2",
            "rtsp://<redacted>",
            ("camuser", "p@ss", "rd"),
        ),
        (
            "rtsp://camuser:1234/secret@192.168.1.25:554/stream2",
            "rtsp://<redacted>",
            ("camuser", "1234", "secret"),
        ),
        (
            "rtsp://camuser:p?ss@192.168.1.25:554/stream2",
            "rtsp://<redacted>",
            ("camuser", "p?ss"),
        ),
        (
            "rtsp://camuser:p#ss@192.168.1.25:554/stream2",
            "rtsp://<redacted>",
            ("camuser", "p#ss"),
        ),
        (
            "rtsp://192.168.1.25:554/stream2?passwd=s1&user=s2&username=s3&auth=s4"
            "&authorization=s5&access_token=s6&api_key=s7&apikey=s8&secret=s9"
            "&sid=s10&sessionid=s11&sig=s12&ok=1",
            "rtsp://192.168.1.25:554/stream2?passwd=***&user=***&username=***&auth=***"
            "&authorization=***&access_token=***&api_key=***&apikey=***&secret=***"
            "&sid=***&sessionid=***&sig=***&ok=1",
            ("s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12"),
        ),
        (
            "rtsp://192.168.1.25:554/stream2?password=sem1;token=sem2&ch=1;SIG=sem3#fragsecret",
            "rtsp://192.168.1.25:554/stream2?password=***;token=***&ch=1;SIG=***#***",
            ("sem1", "sem2", "sem3", "fragsecret"),
        ),
        (
            "rtsp://192.168.1.25:554/stream2;password=topsecret;mode=live?%20password=qsecret&ch=2",
            "rtsp://192.168.1.25:554/stream2;password=***;mode=live?%20password=***&ch=2",
            ("topsecret", "qsecret"),
        ),
        (
            "rtsp://[bad-ipv6-secret",
            "rtsp://<redacted>",
            ("bad-ipv6-secret",),
        ),
        (
            "not-a-url-secret-value",
            "<redacted>",
            ("not-a-url-secret-value", "secret"),
        ),
    ],
)
def test_redact_url_strips_credentials_and_handles_edge_cases(
    raw_url: str,
    expected: str,
    forbidden: tuple[str, ...],
) -> None:
    redacted = redact_url(raw_url)
    assert redacted == expected
    for secret in forbidden:
        assert secret not in redacted


def test_rtsp_endpoint_hides_raw_url_in_repr_and_str() -> None:
    raw = "rtsp://camuser:top-secret-pw@192.168.1.25:554/stream2"
    redacted = "rtsp://***:***@192.168.1.25:554/stream2"
    endpoint = RtspEndpoint(url=raw, redacted_url=redacted)

    assert endpoint.url == raw
    assert endpoint.redacted_url == redacted
    assert str(endpoint) == redacted
    assert "top-secret-pw" not in repr(endpoint)
    assert "camuser" not in repr(endpoint)
    assert "top-secret-pw" not in str(endpoint)


def test_load_rtsp_endpoint_prefers_rtsp_url_and_validates_without_leaking() -> None:
    raw = "rtsps://camuser:url-secret@192.168.1.25:322/stream2?token=toksecret"
    endpoint = load_rtsp_endpoint(
        CameraConfig(),
        environ={"RTSP_URL": f"  {raw}  "},
    )
    assert endpoint.url == raw
    assert endpoint.redacted_url == "rtsps://***:***@192.168.1.25:322/stream2?token=***"
    assert "url-secret" not in str(endpoint)
    assert "toksecret" not in repr(endpoint)

    for bad_url in (
        "http://camuser:badsecret@192.168.1.25/stream2",
        "rtsp://",
        "rtsp://camuser:badsecret@192.168.1.25:99999/stream2",
        "rtsp://camuser:bad/secret@192.168.1.25:554/stream2",
        "rtsp://camuser:1234/badsecret@192.168.1.25:554/stream2",
        "rtsp://camuser:bad?secret@192.168.1.25:554/stream2",
        "rtsp://camuser:bad#secret@192.168.1.25:554/stream2",
        "rtsp://camuser:badsecret@192.168.1.25:0/stream2",
        "rtsp://camuser:bad secret@192.168.1.25:554/stream2",
        "rtsp://camuser:bad'secret@192.168.1.25:554/stream2",
        'rtsp://camuser:bad"secret@192.168.1.25:554/stream2',
        "rtsp://camuser:bad<secret@192.168.1.25:554/stream2",
        "rtsp://camuser:bad>secret@192.168.1.25:554/stream2",
        "rtsp://camuser:pw@192.168.1.25:554/stream2?tok=bad secret",
        "not-even-a-url-badsecret",
    ):
        with pytest.raises(ValueError) as exc_info:
            load_rtsp_endpoint(CameraConfig(), environ={"RTSP_URL": bad_url})
        msg = str(exc_info.value)
        for leaked in (
            "badsecret",
            "bad/secret",
            "bad?secret",
            "bad#secret",
            "bad secret",
            "bad'secret",
            'bad"secret',
            "bad<secret",
            "bad>secret",
        ):
            assert leaked not in msg


def test_load_rtsp_endpoint_builds_encoded_url_from_camera_config_and_env() -> None:
    camera = CameraConfig(host="192.168.1.25", port=554, stream_path="stream2")
    endpoint = load_rtsp_endpoint(
        camera,
        environ={"RTSP_USERNAME": "cam@home", "RTSP_PASSWORD": "p:a/s@s%w?rd#1"},
    )
    assert (
        endpoint.url
        == "rtsp://cam%40home:p%3Aa%2Fs%40s%25w%3Frd%231@192.168.1.25:554/stream2"
    )
    assert endpoint.redacted_url == "rtsp://***:***@192.168.1.25:554/stream2"
    assert "p%3Aa" not in str(endpoint)
    assert "cam%40home" not in repr(endpoint)


def test_load_rtsp_endpoint_brackets_ipv6_hosts() -> None:
    bare_v6 = load_rtsp_endpoint(
        CameraConfig(host="::1", port=8554, stream_path="live/stream2"),
        environ={"RTSP_USERNAME": "u", "RTSP_PASSWORD": "p"},
    )
    assert bare_v6.url == "rtsp://u:p@[::1]:8554/live/stream2"
    assert bare_v6.redacted_url == "rtsp://***:***@[::1]:8554/live/stream2"

    bracketed_v6 = load_rtsp_endpoint(
        CameraConfig(host="[2001:db8::5]", port=554, stream_path="stream2"),
        environ={"RTSP_USERNAME": "u", "RTSP_PASSWORD": "p"},
    )
    assert bracketed_v6.url == "rtsp://u:p@[2001:db8::5]:554/stream2"
    assert bracketed_v6.redacted_url == "rtsp://***:***@[2001:db8::5]:554/stream2"


def test_load_rtsp_endpoint_reads_dotenv_without_mutating_os_environ_and_reports_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RTSP_URL", raising=False)
    monkeypatch.delenv("RTSP_USERNAME", raising=False)
    monkeypatch.delenv("RTSP_PASSWORD", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    env_file = tmp_path / "rtsp.env"
    env_file.write_text(
        "RTSP_USERNAME=env-cam\nRTSP_PASSWORD='pw-${HOME}-literal'\n",
        encoding="utf-8",
    )
    endpoint = load_rtsp_endpoint(
        CameraConfig(host="192.168.1.30"),
        env_file=Path("~/rtsp.env"),
        environ={},
    )
    assert endpoint.url == "rtsp://env-cam:pw-%24%7BHOME%7D-literal@192.168.1.30:554/stream2"
    assert "RTSP_USERNAME" not in os.environ
    assert "RTSP_PASSWORD" not in os.environ

    # Missing camera.host when RTSP_URL is blank/absent.
    with pytest.raises(ValueError, match="camera.host"):
        load_rtsp_endpoint(CameraConfig(), environ={"RTSP_USERNAME": "u", "RTSP_PASSWORD": "p"})

    # Missing username/password names only missing vars, never present secret.
    secret = "do-not-leak-rtsp-pw"
    with pytest.raises(MissingCredentialError) as missing_user:
        load_rtsp_endpoint(
            CameraConfig(host="192.168.1.30"),
            environ={"RTSP_URL": "   ", "RTSP_USERNAME": "", "RTSP_PASSWORD": secret},
        )
    assert "RTSP_USERNAME" in str(missing_user.value)
    assert "RTSP_PASSWORD" not in str(missing_user.value)
    assert secret not in str(missing_user.value)

    # Discovers cwd .env when env_file and environ are omitted.
    cwd_env = tmp_path / ".env"
    cwd_env.write_text("RTSP_URL=rtsp://u:p@192.168.1.40:554/stream2\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cwd_endpoint = load_rtsp_endpoint(CameraConfig())
    assert cwd_endpoint.redacted_url == "rtsp://***:***@192.168.1.40:554/stream2"
    assert "RTSP_URL" not in os.environ
