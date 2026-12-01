from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from control_plane.config_loader.loader import DecisionModelConfig
from control_plane.jev_client.client import (
    DecisionResult,
    JevDecisionClient,
    MalformedDecisionError,
    QuestionSpec,
)
from control_plane.privacy.redactor import redact_secrets


def _cfg(
    *,
    model_id: str = "clef",
    base_url: str = "https://cf.test/ai/run/",
    auth_token: str = "tok",
    llm_type: str = "openai_response",
) -> DecisionModelConfig:
    return DecisionModelConfig(
        model_id=model_id,
        base_url=base_url,
        auth_token=auth_token,
        llm_type=llm_type,
    )


def _qs(n: int = 2) -> list[QuestionSpec]:
    return [
        QuestionSpec(id=f"q{i + 1}", prompt=f"Question {i + 1}?", options=["yes", "no", "unclear"])
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Secret redactor tests
# ---------------------------------------------------------------------------


def test_redactor_masks_tokens_and_keys():
    cleaned, count = redact_secrets(
        "Authorization: Bearer sk-abc12345678901234567890 and ghp_1234567890abcdef1234567890abcdef1234"
    )
    assert count == 2
    assert "sk-abc" not in cleaned
    assert "ghp_1234" not in cleaned


def test_redactor_masks_all_supported_secret_families_and_is_idempotent():
    pem_block = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEAnFakeKeyMaterialLineOne1234567890\n"
        "MIIEowIBAAKCAQEAnFakeKeyMaterialLineTwo1234567890\n"
        "-----END RSA PRIVATE KEY-----"
    )
    raw = "\n".join(
        [
            "openai=sk-proj-abcdefghijklmnopqrstuvwxyz123456",
            "anthropic=sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456",
            "github=github_pat_11ABCDEF0123456789_abcdefghijklmnopqrstuv",
            "aws=AKIAIOSFODNN7EXAMPLE",
            "slack=" + "-".join(["xoxb", "123456789012", "123456789012", "abcdefghijklmnop"]),
            "CLOUDFLARE_TOKEN=cf_test_secret_token_9876543210abcdef",
            '{"cloudflare_api_token": "cf_json_secret_token_12345678", "secret": "json_secret_987654"}',
            "Authorization: Bearer opaque.bearer.token.value.12345",
            pem_block,
        ]
    )
    cleaned, count = redact_secrets(raw)
    assert count == 10
    for leaked in (
        "sk-proj-",
        "sk-ant-",
        "github_pat_",
        "AKIAIOSFODNN7EXAMPLE",
        "xoxb-123456789012",
        "cf_test_secret_token",
        "cf_json_secret_token",
        "json_secret_987654",
        "opaque.bearer.token",
        "MIIEowIBAAKCAQEA",
    ):
        assert leaked not in cleaned

    # Idempotency & benign text preservation
    recleaned, second_count = redact_secrets(cleaned)
    assert recleaned == cleaned
    assert second_count == 0

    benign = "Fix max_output_tokens = 393216 in task-1234567890abcdef using sk-learn"
    benign_cleaned, benign_count = redact_secrets(benign)
    assert benign_cleaned == benign
    assert benign_count == 0


# ---------------------------------------------------------------------------
# QuestionSpec validation tests
# ---------------------------------------------------------------------------


def test_question_spec_validation_rules():
    q = QuestionSpec(id="q1", prompt="Needs grouping?", options=["yes", "no", "unclear"])
    assert q.id == "q1"

    with pytest.raises(ValidationError):
        QuestionSpec(id="q1", prompt="Missing unclear", options=["yes", "no"])

    with pytest.raises(ValidationError):
        QuestionSpec(id="", prompt="Empty id", options=["yes", "unclear"])

    with pytest.raises(ValidationError):
        QuestionSpec(id="q1", prompt="   ", options=["yes", "unclear"])

    with pytest.raises(ValidationError):
        QuestionSpec(id="q1", prompt="Only one unique option", options=["unclear"])

    with pytest.raises(ValidationError):
        QuestionSpec(id="q1", prompt="Duplicate options", options=["yes", "yes", "unclear"])


# ---------------------------------------------------------------------------
# Live Cloudflare Clef wire protocol & URL joining tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_classify_once_cloudflare_live_wire_fixture_and_url_joining():
    # Anonymized live response captured from Cloudflare Workers AI @cf/cloudflare/clef
    live_wire_response = {
        "result": {
            "model": "clef",
            "answers": {
                "q1": {
                    "type": "choice",
                    "choice": "no",
                    "probabilities": {"yes": 0.0041, "no": 0.9821, "unclear": 0.0138},
                    "confidence": 0.9472,
                },
                "q2": {
                    "type": "choice",
                    "choice": "no",
                    "probabilities": {"yes": 0.2643, "no": 0.4796, "unclear": 0.2561},
                    "confidence": 0.0482,
                },
            },
            "usage": {"input_tokens": 249, "output_tokens": 0},
        },
        "success": True,
        "errors": [],
        "messages": [],
    }

    captured: dict[str, object] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization")
        captured["body"] = json.loads(req.content.decode("utf-8"))
        return httpx.Response(200, json=live_wire_response)

    cfg = _cfg(
        model_id="clef",
        base_url="https://api.cloudflare.com/client/v4/accounts/example-account/ai/run///",
        auth_token="cf-test-token",
    )
    qs = [
        QuestionSpec(
            id="q1",
            prompt="Does this task require multi-file architectural refactoring?",
            options=["yes", "no", "unclear"],
        ),
        QuestionSpec(
            id="q2",
            prompt="Is critical context missing from the problem description?",
            options=["yes", "no", "unclear"],
        ),
    ]
    packet = "Authorization: Bearer sk-abc12345678901234567890 fix bug"

    async with JevDecisionClient(
        cfg,
        cost_per_call_usd=0.0002,
        transport=httpx.MockTransport(handler),
    ) as client:
        res = await client.classify_once(packet, qs)

    assert isinstance(res, DecisionResult)
    assert captured["url"] == (
        "https://api.cloudflare.com/client/v4/accounts/example-account/ai/run/@cf/cloudflare/clef"
    )
    assert "//" not in str(captured["url"]).replace("https://", "")
    assert captured["auth"] == "Bearer cf-test-token"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "clef"
    assert "sk-abc123" not in body["state"]
    assert body["questions"]["q1"]["type"] == "choice"
    assert body["questions"]["q1"]["criteria"] == {
        "yes": "yes",
        "no": "no",
        "unclear": "unclear",
    }

    assert res.raw_question_count == 2
    assert res.classifier_cost_usd == pytest.approx(0.0002)
    assert res.latency_ms >= 0.0
    assert res.probabilities["q1"]["no"] == pytest.approx(0.9821)
    assert sum(res.probabilities["q1"].values()) == pytest.approx(1.0)
    assert sum(res.probabilities["q2"].values()) == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_classify_once_supports_custom_clef_slug_and_openai_response_envelope():
    seen_urls: list[str] = []

    def cf_flash_handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        body = json.loads(req.content.decode("utf-8"))
        assert body["model"] == "clef-flash"
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": {
                    "model": "clef-flash",
                    "answers": {
                        "q1": {
                            "type": "choice",
                            "choice": "yes",
                            "probabilities": {"yes": 0.7, "no": 0.2, "unclear": 0.1},
                        }
                    },
                },
            },
        )

    client_cf = JevDecisionClient(
        _cfg(base_url="https://cf.test/ai/run"),
        clef_model_slug="@cf/cloudflare/clef-flash",
        transport=httpx.MockTransport(cf_flash_handler),
    )
    res_cf = await client_cf.classify_once("hello", _qs(1))
    assert seen_urls[-1] == "https://cf.test/ai/run/@cf/cloudflare/clef-flash"
    assert res_cf.probabilities["q1"]["yes"] == pytest.approx(0.7)

    def openai_resp_handler(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        return httpx.Response(
            200,
            json={
                "id": "resp_1",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(
                                    {"answers": {"q1": {"yes": 0.6, "no": 0.3, "unclear": 0.1}}}
                                ),
                            }
                        ],
                    }
                ],
            },
        )

    client_oai = JevDecisionClient(
        _cfg(model_id="jev-router", base_url="https://api.example.test/v1/", llm_type="openai_response"),
        transport=httpx.MockTransport(openai_resp_handler),
    )
    res_oai = await client_oai.classify_once("hello", _qs(1))
    assert seen_urls[-1] == "https://api.example.test/v1/responses"
    assert res_oai.probabilities["q1"]["yes"] == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# Strict single-call validation & probability normalization tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_classify_once_rejects_partial_answers_without_retrying():
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"answers": {"q1": {"yes": 0.8, "no": 0.1, "unclear": 0.1}}})

    cfg = _cfg(model_id="clef", base_url="https://cf.test/ai/run/", auth_token="tok")
    qs = [
        QuestionSpec(id="q1", prompt="needs grouping?", options=["yes", "no", "unclear"]),
        QuestionSpec(id="q2", prompt="missing evidence?", options=["yes", "no", "unclear"]),
    ]
    client = JevDecisionClient(cfg, transport=httpx.MockTransport(handler))
    with pytest.raises(MalformedDecisionError, match="missing questions"):
        await client.classify_once("task text", qs)
    assert calls == 1


@pytest.mark.asyncio
async def test_classify_once_normalizes_probabilities_within_tolerance():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answers": {
                    "q1": {"yes": 0.784, "no": 0.098, "unclear": 0.098},  # sum = 0.98
                    "q2": {"yes": 0.208, "no": 0.624, "unclear": 0.208},  # sum = 1.04
                }
            },
        )

    client = JevDecisionClient(_cfg(), transport=httpx.MockTransport(handler))
    res = await client.classify_once("task", _qs(2))
    assert sum(res.probabilities["q1"].values()) == pytest.approx(1.0)
    assert res.probabilities["q1"]["yes"] == pytest.approx(0.8)
    assert sum(res.probabilities["q2"].values()) == pytest.approx(1.0)
    assert res.probabilities["q2"]["no"] == pytest.approx(0.6)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_payload,match_pattern",
    [
        ({"answers": {"q1": {"yes": 0.9, "no": 0.1}}}, "unclear"),
        ({"answers": {"q1": {"yes": 0.9, "unclear": 0.1}}}, "missing options"),
        ({"answers": {"q1": {"yes": 0.7, "no": 0.1, "unclear": 0.1, "maybe": 0.1}}}, "extra"),
        ({"answers": {"q1": {"yes": 1.2, "no": 0.0, "unclear": 0.0}}}, "outside"),
        ({"answers": {"q1": {"yes": -0.1, "no": 0.6, "unclear": 0.5}}}, "outside"),
        ({"answers": {"q1": {"yes": True, "no": 0.0, "unclear": 0.0}}}, "invalid"),
        ({"answers": {"q1": {"yes": 0.5, "no": 0.2, "unclear": 0.2}}}, "sum"),
        ({"answers": {"q1": {"yes": 0.6, "no": 0.3, "unclear": 0.2}}}, "sum"),
        ({"success": False, "errors": [{"message": "upstream err"}]}, "success"),
        ({"not_answers": {}}, "answers"),
        (
            {
                "answers": {
                    "q1": {
                        "type": "choice",
                        "choice": "bogus",
                        "probabilities": {"yes": 0.7, "no": 0.2, "unclear": 0.1},
                    }
                }
            },
            "expected options",
        ),
        (
            {
                "answers": {
                    "q1": {"yes": 0.7, "no": 0.2, "unclear": 0.1},
                    "q_extra": {"yes": 0.7, "no": 0.2, "unclear": 0.1},
                }
            },
            "unexpected questions",
        ),
    ],
)
async def test_classify_once_rejects_malformed_probability_payloads_single_call(
    bad_payload: dict[str, object], match_pattern: str
):
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=bad_payload)

    client = JevDecisionClient(_cfg(), transport=httpx.MockTransport(handler))
    with pytest.raises(MalformedDecisionError, match=match_pattern):
        await client.classify_once("task", _qs(1))
    assert calls == 1


@pytest.mark.asyncio
async def test_classify_once_rejects_nan_non_2xx_invalid_json_and_timeout_with_one_call():
    # NaN in raw JSON text
    calls = 0

    def nan_handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            content=b'{"answers": {"q1": {"yes": NaN, "no": 0.5, "unclear": 0.5}}}',
            headers={"content-type": "application/json"},
        )

    with pytest.raises(MalformedDecisionError):
        await JevDecisionClient(_cfg(), transport=httpx.MockTransport(nan_handler)).classify_once(
            "task", _qs(1)
        )
    assert calls == 1

    # Non-2xx status
    calls = 0

    def status_handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, text="secret token leaked?")

    with pytest.raises(MalformedDecisionError, match="503"):
        await JevDecisionClient(
            _cfg(auth_token="super-secret-token"),
            transport=httpx.MockTransport(status_handler),
        ).classify_once("task", _qs(1))
    assert calls == 1

    # Invalid JSON
    calls = 0

    def bad_json_handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=b"<html>bad gateway</html>")

    with pytest.raises(MalformedDecisionError, match="Invalid JSON"):
        await JevDecisionClient(_cfg(), transport=httpx.MockTransport(bad_json_handler)).classify_once(
            "task", _qs(1)
        )
    assert calls == 1

    # Timeout / transport error
    calls = 0

    def timeout_handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=req)

    with pytest.raises(MalformedDecisionError):
        await JevDecisionClient(_cfg(), transport=httpx.MockTransport(timeout_handler)).classify_once(
            "task", _qs(1)
        )
    assert calls == 1


@pytest.mark.asyncio
async def test_classify_once_enforces_question_limits_and_uniqueness_before_http():
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(req.content.decode("utf-8"))
        qids = list(body["questions"].keys())
        return httpx.Response(
            200,
            json={"answers": {qid: {"yes": 0.5, "no": 0.4, "unclear": 0.1} for qid in qids}},
        )

    client = JevDecisionClient(_cfg(), redact_enabled=False, transport=httpx.MockTransport(handler))

    with pytest.raises(ValueError):
        await client.classify_once("task", [])

    with pytest.raises(ValueError):
        await client.classify_once("task", _qs(10))

    dup_qs = [
        QuestionSpec(id="dup", prompt="Q1", options=["yes", "no", "unclear"]),
        QuestionSpec(id="dup", prompt="Q2", options=["yes", "no", "unclear"]),
    ]
    with pytest.raises(ValueError):
        await client.classify_once("task", dup_qs)

    assert calls == 0

    # Batch mode allows up to 60, rejects 61
    batch_res = await client.classify_once("Bearer sk-should-not-redact", _qs(60), allow_candidate_batch=True)
    assert batch_res.raw_question_count == 60
    assert calls == 1

    with pytest.raises(ValueError):
        await client.classify_once("task", _qs(61), allow_candidate_batch=True)
    assert calls == 1


@pytest.mark.asyncio
async def test_redact_disabled_preserves_outbound_text():
    seen_state = ""

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal seen_state
        seen_state = json.loads(req.content.decode("utf-8"))["state"]
        return httpx.Response(200, json={"answers": {"q1": {"yes": 0.8, "no": 0.1, "unclear": 0.1}}})

    client = JevDecisionClient(_cfg(), redact_enabled=False, transport=httpx.MockTransport(handler))
    raw = "Bearer sk-abc12345678901234567890"
    await client.classify_once(raw, _qs(1))
    assert seen_state == raw
