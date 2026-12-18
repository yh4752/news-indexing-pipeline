import json
from typing import Any

import httpx
import pytest

from news_rag_reconstruction.adapters.date_http import ChatDateConfig, DateModelError, HttpDateModel


def config(**changes: Any) -> ChatDateConfig:
    values: dict[str, Any] = dict(
        endpoint="https://fixture.invalid/v1/chat/completions",
        model="explicit-model",
        timeout_seconds=30,
        max_response_bytes=4096,
        max_output_tokens=256,
    )
    values.update(changes)
    return ChatDateConfig(**values)


def envelope(**changes: Any) -> dict[str, Any]:
    choice: dict[str, Any] = dict(
        index=0, finish_reason="stop", message=dict(role="assistant", content='{"status":"none"}')
    )
    choice.update(changes)
    return dict(choices=[choice])


def test_explicit_http_contract_auth_and_schema() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert str(request.url) == config().endpoint
        assert body["model"] == "explicit-model"
        assert body["messages"] == [
            dict(role="system", content="system fixture"),
            dict(role="user", content="query fixture"),
        ]
        assert body["response_format"]["json_schema"] == dict(
            name="news_date_range", strict=True, schema={"x": 1}
        )
        assert body["stream"] is False
        assert body["max_completion_tokens"] == 256
        assert "temperature" not in body
        assert request.headers["authorization"] == "Bearer fixture-secret"
        assert request.extensions["timeout"]["read"] == 30
        return httpx.Response(200, json=envelope())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        model = HttpDateModel(client, config(), "fixture-secret")
        assert model.complete("system fixture", "query fixture", {"x": 1}) == '{"status":"none"}'


def test_no_auth_and_optional_temperature() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        assert json.loads(request.content)["temperature"] == 0
        return httpx.Response(200, json=envelope())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        HttpDateModel(client, config(temperature=0)).complete("s", "u", {})


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"choices": []},
        {"choices": [envelope()["choices"][0]] * 2},
        envelope(finish_reason="length"),
        envelope(finish_reason="content_filter"),
        envelope(message=dict(role="assistant", content=None, refusal="fixture-private")),
        envelope(message=dict(role="user", content="fixture-private")),
        envelope(message=dict(role="assistant", content="")),
        envelope(message=dict(role="assistant", content="{}", tool_calls=[{}])),
        envelope(message=dict(role="assistant", content="{}", function_call={})),
        envelope(index=True),
        {"choices": [None]},
    ],
)
def test_incomplete_refused_or_bad_envelope_is_error(values: Any) -> None:
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=values))
    ) as c:
        with pytest.raises(DateModelError) as error:
            HttpDateModel(c, config()).complete("s", "u", {})
        assert "fixture-private" not in str(error.value)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not JSON fixture-private"),
        httpx.Response(200, content=b"[]"),
        httpx.Response(200, content=b"x" * 4097),
        httpx.Response(200, content=b"\xff"),
        httpx.Response(401, content=b"fixture-private fixture-secret"),
        httpx.Response(302, headers={"location": "https://other.invalid"}),
    ],
)
def test_http_and_bounded_decode_errors_do_not_echo_content(response: httpx.Response) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response

    with httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
        with pytest.raises(DateModelError) as error:
            HttpDateModel(client, config(), "fixture-secret").complete("s", "u", {})
    assert calls == 1
    assert "fixture-secret" not in str(error.value)
    assert "fixture-private" not in str(error.value)


def test_timeout_is_sanitized_and_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("fixture-secret", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(DateModelError) as error:
            HttpDateModel(client, config()).complete("s", "u", {})
    assert calls == 1 and "fixture-secret" not in str(error.value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("endpoint", "not a URL"),
        ("endpoint", "https://user:secret@fixture.invalid/chat"),
        ("endpoint", "https://fixture.invalid/chat?key=secret"),
        ("endpoint", "ftp://fixture.invalid"),
        ("model", ""),
        ("timeout_seconds", True),
        ("timeout_seconds", float("inf")),
        ("timeout_seconds", 0),
        ("max_response_bytes", True),
        ("max_response_bytes", 0),
        ("max_output_tokens", 0),
        ("temperature", float("nan")),
        ("api_key_env", "bad-var"),
    ],
)
def test_bad_config_rejected_before_io(field: str, value: Any) -> None:
    with pytest.raises(ValueError):
        config(**{field: value})


@pytest.mark.parametrize("key", ["", "fixture\nsecret"])
def test_bad_auth_rejected_before_io(key: str) -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(500))) as client:
        with pytest.raises(ValueError):
            HttpDateModel(client, config(), key)
