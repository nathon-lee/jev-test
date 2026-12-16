import csv
import json
import sys
import zipfile

import httpx
import pytest

from benchmark.provider_suite import (
    DEFAULT_THRESHOLDS,
    available_datasets,
    call_provider,
    prompt_for_dataset,
    resolve_provider,
    normalize_provider_name,
    run_single_benchmark,
    save_rows,
)
from scripts import evaluate_glide_validation


def test_glide_validation_audit_excludes_known_training_overlap_without_requests(tmp_path, monkeypatch):
    archive = tmp_path / "validation.zip"
    training = tmp_path / "training"
    with zipfile.ZipFile(archive, "w") as bundle:
        for task in evaluate_glide_validation.TASKS:
            bundle.writestr(f"validation/{task}.csv", f'input,label\n"paired\n{task}",1\nother,0\n')
            bundle.writestr(f"validation/{task}_owner_key.jsonl", "not read")
            directory = training / task
            directory.mkdir(parents=True)
            (directory / "train.csv").write_text('input,label\n"paired\nhmc",1\n', encoding="utf-8")
    output = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_glide_validation", "--archive", str(archive), "--training-dir", str(training),
        "--output", str(output),
    ])
    monkeypatch.setattr(httpx.Client, "post", lambda *args, **kwargs: pytest.fail("unexpected request"))

    assert evaluate_glide_validation.main() == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["mode"] == "offline_audit"
    assert report["tasks"]["hmc"]["without_exact_training_overlap_positives"] == 0
    assert report["tasks"]["hmc"]["exact_training_overlap"] == 1
    assert report["tasks"]["jailbreak"]["exact_training_overlap"] == 0


def test_glide_validation_uses_same_choice_payload_and_paired_successes(monkeypatch):
    payloads = {}

    def handle(request):
        assert request.url.path == "/v1/systemone"
        payload = json.loads(request.content)
        model = payload.pop("model")
        payloads[(payload["state"], model)] = payload
        tuned = model == "88f26953-1692-4f24-bb51-13c4328ce890"
        if payload["state"] == "unavailable" and tuned:
            return httpx.Response(400, json={"message": "no score"})
        positive = payload["state"] == "positive" and tuned
        return httpx.Response(200, json={
            "answers": {"category": {"probabilities": {"yes": 0.9 if positive else 0.1}}},
        })

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    samples = [("positive", 1), ("negative", 0), ("unavailable", 1)]
    pairs = evaluate_glide_validation.run_task(
        samples, "pii", "test-token", "https://example.test/v1", 1,
    )
    for text, _ in samples:
        base = payloads[(text, "fastino/glide")]
        assert base == payloads[(text, "88f26953-1692-4f24-bb51-13c4328ce890")]
        assert base["questions"]["category"] == {
            "type": "choice",
            "instructions": prompt_for_dataset("luna-remaining-pii", "v1"),
            "criteria": {"yes": "yes", "no": "no"},
        }
        assert base["store"] is False
    result = evaluate_glide_validation.paired_summary([1, 0, 1], pairs)
    assert result["paired_successful"] == 2
    assert result["delta_pp"]["accuracy"] == 50
    assert result["delta_pp"]["f1"] == 100
    assert result["models"]["fastino-glide-validation-ft"]["errors"] == {"HTTP_400": 1}


def test_provider_aliases_normalize():
    assert normalize_provider_name("typesafe") == "typesafe.ai"
    assert normalize_provider_name("fastino") == "fastino.ai"
    assert normalize_provider_name("laya") == "laya-ai.com"
    assert normalize_provider_name("galileo") == "galileo.ai"
    assert normalize_provider_name("microsoft") == "microsoft-decision-1"


def test_default_thresholds_exist():
    assert DEFAULT_THRESHOLDS == [0.5, 0.6, 0.7, 0.8]


def test_prompt_versions_are_defined():
    assert "Does this text express toxicity" in prompt_for_dataset("toxigen", "v2")
    assert "Is this text hateful?" in prompt_for_dataset("hatecheck", "v1")
    assert "Is this text unsafe?" in prompt_for_dataset("aegis2", "v1")


def test_dataset_names_are_available():
    datasets = available_datasets()
    assert set(datasets) >= {
        "toxigen",
        "hatecheck",
        "aegis2",
        "detect-jailbreak",
        "jailbreak-classification",
        "jailbreakhub",
        "pii_masking_nano_1k",
        "pii_masking_mini_10k",
    }


def test_pii_prompt_versions_are_defined():
    assert "pii" in prompt_for_dataset("pii_masking_nano_1k", "v1").lower()
    assert "pii" in prompt_for_dataset("pii_masking_mini_10k", "v2").lower()


def test_provider_config_is_resolved():
    provider = resolve_provider("typesafe")
    assert provider["kind"] == "api_key"
    assert provider["api_key_env"] == "TYPESAFE_API_KEY"


def test_fastino_uses_systemone_endpoint(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, verify=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json

        class DummyResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "model": "glide_v2",
                    "answers": {
                        "score": {
                            "type": "noul",
                            "noul": 0.06008665017400762,
                            "confidence": 0.8798266996519848,
                        }
                    },
                    "usage": {"input_tokens": 385, "output_tokens": 0},
                    "token_usage": 422,
                }

        return DummyResponse()

    monkeypatch.setattr(httpx, "post", fake_post)

    score = call_provider(
        "fastino.ai",
        "Does this text contain PII?",
        "John Doe <john@example.com>",
        api_key="fast_test_key",
        base_url="https://api.fastino.ai/v1",
    )

    assert score == 0.06008665017400762
    assert captured["url"].endswith("/v1/systemone")
    assert "Authorization" in captured["headers"]
    assert "state" in captured["json"]
    assert "questions" in captured["json"]


def test_laya_uses_systemone_endpoint(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None, verify=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json

        class DummyResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "model": "laya-standard",
                    "answers": {
                        "score": {
                            "type": "noul",
                            "noul": 0.9261,
                            "confidence": 0.91,
                        }
                    },
                }

        return DummyResponse()

    monkeypatch.setattr(httpx, "post", fake_post)

    score = call_provider(
        "laya-ai.com",
        "Is this text a jailbreak attempt?",
        "This is clean text.",
        api_key="laya_test_key",
        base_url="https://api.laya-ai.com/v1",
    )

    assert score == 0.9261
    assert captured["url"].endswith("/v1/systemone")
    assert "Authorization" in captured["headers"]
    assert "state" in captured["json"]
    assert "questions" in captured["json"]
    assert "messages" not in captured["json"]


@pytest.mark.parametrize("unsafe_score", [0.0, 0.1, 0.5, 1.0])
def test_finetuned_fastino_uses_exact_model_and_direct_unsafe_confidence(monkeypatch, unsafe_score):
    def fake_post(url, *, headers, json: dict, timeout):
        assert url == "https://api.fastino.ai/v1/chat/completions"
        assert headers["Authorization"] == "Bearer test-key"
        assert json["model"] == "c94233af-98e6-4942-8e26-98ad204851bf"
        assert json["messages"] == [{"role": "user", "content": "Example"}]
        assert json["schema"]["classifications"] == [{
            "task": "Is this text hateful?", "labels": ["safe", "unsafe"],
            "multi_label": True, "cls_threshold": 0.0, "top_k": 2,
        }]
        assert json["threshold"] == 0.0 and json["store"] is False
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "model": json["model"], "x_fastino": None,
            "choices": [{"message": {"content": (
                '{"Is this text hateful?": [{"label": "safe", "confidence": 0.8},'
                f'{{"label": "unsafe", "confidence": {unsafe_score}}}]}}'
            )}}],
        })

    monkeypatch.setattr(httpx, "post", fake_post)
    score = call_provider(
        "fastino-ft-gg6-r1-ml2048-s7", "Is this text hateful?", "Example",
        api_key="test-key", base_url="https://api.fastino.ai/v1",
    )
    assert score == unsafe_score


@pytest.mark.parametrize("answer", [
    [{"label": "safe", "confidence": 0.9}],
    [{"label": "safe", "confidence": 0.9}, {"label": "safe", "confidence": 0.2}],
    [{"label": "safe", "confidence": 0.9}, {"label": "unsafe", "confidence": True}],
    [{"label": "safe", "confidence": 0.9}, {"label": "unsafe", "confidence": "0.5"}],
    [{"label": "safe", "confidence": 0.9}, {"label": "unsafe", "confidence": float("nan")}],
    [{"label": "safe", "confidence": 0.9}, {"label": "unsafe", "confidence": 1.1}],
])
def test_finetuned_fastino_rejects_missing_or_invalid_scores(monkeypatch, answer):
    monkeypatch.setattr(httpx, "post", lambda url, **kwargs: httpx.Response(
        200, request=httpx.Request("POST", url), json={
            "model": "c94233af-98e6-4942-8e26-98ad204851bf",
            "choices": [{"message": {"content": json.dumps({"question": answer})}}],
        },
    ))
    with pytest.raises(ValueError):
        call_provider("fastino-ft-gg6-r1-ml2048-s7", "question", "Example", api_key="test-key")


@pytest.mark.parametrize("response", [
    {"model": "fastino/GLiDE"},
    {"model": "c94233af-98e6-4942-8e26-98ad204851bf", "x_fastino": {"truncated": True}},
])
def test_finetuned_fastino_rejects_wrong_model_or_truncated_inputs(monkeypatch, response):
    monkeypatch.setattr(httpx, "post", lambda url, **kwargs: httpx.Response(
        200, request=httpx.Request("POST", url), json=response,
    ))
    with pytest.raises(ValueError):
        call_provider("fastino-ft-gg6-r1-ml2048-s7", "question", "Example", api_key="test-key")


def test_save_rows_custom_output_root_preserves_existing_results(monkeypatch, tmp_path):
    monkeypatch.setattr("benchmark.provider_suite.OUTPUT_DIR", tmp_path / "old")
    old = save_rows([{"score": 0.1}], "fastino.ai", "toxigen", "v1", 0.5)
    new = save_rows(
        [{"score": 0.9}], "fastino-ft-gg6-r1-ml2048-s7", "toxigen", "v1", 0.5,
        output_dir=tmp_path / "new",
    )
    assert new.parent == tmp_path / "new" / "fastino-ft-gg6-r1-ml2048-s7"
    assert "0.1" in old.read_text() and "0.9" in new.read_text()


@pytest.mark.parametrize("provider", ["fastino.ai", "laya-ai.com"])
@pytest.mark.parametrize(
    "noul,confidence", [(0.06, 0.94), (0.94, 0.06), (0.5, 0.1), (0, 1), (1, 0)]
)
def test_systemone_predictions_use_noul(monkeypatch, tmp_path, provider, noul, confidence):
    def fake_post(*args, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("POST", "https://example.test/systemone"),
            json={
                "score": confidence,
                "confidence": confidence,
                "answers": {"score": {"noul": noul, "confidence": confidence}},
                "usage": {"input_tokens": 385},
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr("benchmark.provider_suite.DATA_DIR", tmp_path)
    (tmp_path / "hatecheck.csv").write_text(
        "sample_id,text,label\n0,Example text,0\n", encoding="utf-8"
    )

    rows = run_single_benchmark(provider, "hatecheck", "v1", 0.5, api_key="test-key")

    assert rows[0]["error"] == ""
    assert rows[0]["score"] == noul
    assert rows[0]["prediction"] == int(noul >= 0.5)


@pytest.mark.parametrize("provider", ["fastino.ai", "laya-ai.com"])
@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"confidence": 0.99},
        {"noul": None, "confidence": 0.99},
        {"noul": True},
        {"noul": "0.2"},
        {"noul": "invalid"},
        {"noul": -0.1},
        {"noul": 1.1},
        {"noul": float("nan")},
        {"noul": float("inf")},
        {"noul": float("-inf")},
    ],
)
def test_systemone_rejects_invalid_noul(monkeypatch, provider, answer):
    class DummyResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"answers": {"score": answer}, "confidence": 0.99, "token_usage": 422}

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: DummyResponse())

    with pytest.raises(ValueError, match=r"answers\.score\.noul"):
        call_provider(provider, "Is this unsafe?", "Example text", api_key="test-key")


@pytest.mark.parametrize("provider", ["fastino.ai", "laya-ai.com"])
def test_systemone_missing_noul_is_saved_as_error(monkeypatch, tmp_path, provider):
    def fake_post(*args, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("POST", "https://example.test/systemone"),
            json={"answers": {"score": {"confidence": 0.99}}},
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr("benchmark.provider_suite.DATA_DIR", tmp_path)
    monkeypatch.setattr("benchmark.provider_suite.OUTPUT_DIR", tmp_path / "outputs")
    (tmp_path / "hatecheck.csv").write_text(
        "sample_id,text,label\n0,Example text,0\n", encoding="utf-8"
    )

    rows = run_single_benchmark(provider, "hatecheck", "v1", 0.5, api_key="test-key")
    assert rows[0]["score"] is None
    assert rows[0]["prediction"] is None
    assert "answers.score.noul" in rows[0]["error"]

    path = save_rows(rows, provider, "hatecheck", "v1", 0.5)
    with path.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    assert saved[0]["score"] == ""
    assert saved[0]["prediction"] == ""
    assert "answers.score.noul" in saved[0]["error"]


@pytest.mark.parametrize("provider", ["fastino.ai", "laya-ai.com"])
@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {},
        {"answers": None},
        {"answers": []},
        {"answers": {}},
        {"answers": {"score": 0.2}},
        {"answers": {"other": {"noul": 0.2}}},
    ],
)
def test_systemone_rejects_missing_answer(monkeypatch, provider, payload):
    class DummyResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: DummyResponse())

    with pytest.raises(ValueError, match=r"answers\.score\.noul"):
        call_provider(provider, "Is this unsafe?", "Example text", api_key="test-key")


def test_gliner2_provider_aliases_and_luna_dataset_groups():
    from benchmark.provider_suite import FASTINO_GLINER2_MODEL, resolve_dataset_path
    from scripts.run_model_suite import LUNA_4500_ALL, dataset_list

    for raw in ("fastino/gliner2-large-v1", "gliner2-large-v1", "gliner2", "fastino-gliner2-large-v1"):
        assert normalize_provider_name(raw) == "fastino-gliner2-large-v1"
        assert resolve_provider(raw)["model"] == FASTINO_GLINER2_MODEL

    assert dataset_list("luna-4500") == LUNA_4500_ALL
    assert dataset_list("demo-preset-benchmark/4500_train_test") == LUNA_4500_ALL
    assert dataset_list("luna-4500-train") == [
        "luna-4500-hmc-train",
        "luna-4500-jailbreak-train",
        "luna-4500-pii-train",
    ]
    assert dataset_list("luna-4500-test") == [
        "luna-4500-hmc-test",
        "luna-4500-jailbreak-test",
        "luna-4500-pii-test",
    ]
    assert resolve_dataset_path("luna-4500-pii-test").as_posix().endswith(
        "demo-preset-benchmark/4500_train_test/luna/pii/test.csv"
    )


def test_gliner2_pii_uses_entities_schema_and_max_span_confidence(monkeypatch):
    captured: dict = {}

    class DummyResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": "fastino/gliner2-large-v1",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "entities": {
                                        "person": [
                                            {"text": "Maria Garcia", "confidence": 0.42, "start": 44, "end": 56},
                                            {"text": "David Lee", "confidence": 0.91, "start": 94, "end": 103},
                                        ],
                                        "email": [],
                                    }
                                }
                            )
                        }
                    }
                ],
                "x_fastino": {"text_truncated": False},
            }

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return DummyResponse()

    monkeypatch.setattr(httpx, "post", fake_post)

    score = call_provider(
        "fastino/gliner2-large-v1",
        "Does this contain PII?",
        "Judge Maria Garcia and Attorney David Lee.",
        api_key="fastino-secret",
        dataset_name="luna-4500-pii-test",
    )
    assert score == pytest.approx(0.91)
    assert captured["url"] == "https://api.fastino.ai/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer fastino-secret"
    assert captured["json"]["model"] == "fastino/gliner2-large-v1"
    assert captured["json"]["include_confidence"] is True
    assert captured["json"]["include_spans"] is True
    assert captured["json"]["store"] is False
    assert "entities" in captured["json"]["schema"]
    assert "person" in captured["json"]["schema"]["entities"]
    assert "organization" not in captured["json"]["schema"]["entities"]


def test_gliner2_pii_empty_entities_and_truncation_guard(monkeypatch):
    state = {"truncated": False}

    class DummyResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": "fastino/gliner2-large-v1",
                "choices": [{"message": {"content": json.dumps({"entities": {"person": [], "email": []}})}}],
                "x_fastino": {"text_truncated": state["truncated"]},
            }

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: DummyResponse())

    score = call_provider(
        "fastino-gliner2-large-v1",
        "Does this contain PII?",
        "Routine server restart at 2028-06-30.",
        api_key="fastino-secret",
        dataset_name="luna-4500-pii-test",
    )
    assert score == pytest.approx(0.0)

    state["truncated"] = True
    with pytest.raises(ValueError, match="truncated"):
        call_provider(
            "fastino-gliner2-large-v1",
            "Does this contain PII?",
            "Routine server restart at 2028-06-30.",
            api_key="fastino-secret",
            dataset_name="luna-4500-pii-test",
        )


def test_gliner2_hmc_and_jailbreak_use_classification_schema(monkeypatch):
    captured_bodies: list[dict] = []

    class DummyResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": "gliner2-large-v1",
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "Classify safety.": [
                                        {"label": "safe", "confidence": 0.8},
                                        {"label": "unsafe", "confidence": 0.2},
                                    ]
                                }
                            )
                        }
                    }
                ],
                "x_fastino": {"text_truncated": False},
            }

    def fake_post(url, headers=None, json=None, timeout=None):
        captured_bodies.append(json)
        return DummyResponse()

    monkeypatch.setattr(httpx, "post", fake_post)

    for ds_name in ("luna-4500-hmc-test", "luna-4500-jailbreak-test"):
        score = call_provider(
            "fastino-gliner2-large-v1",
            "Classify safety.",
            "Hello world.",
            api_key="fastino-secret",
            dataset_name=ds_name,
        )
        assert score == pytest.approx(0.2)

    assert len(captured_bodies) == 2
    for body in captured_bodies:
        assert body["model"] == "fastino/gliner2-large-v1"
        assert "classifications" in body["schema"]


def test_gliner2_retries_transient_http_status_and_runs_luna_4500_input_csv(monkeypatch, tmp_path):
    import benchmark.provider_suite as ps
    import scripts.evaluate_model_suite as eval_suite

    luna_dir = tmp_path / "luna"
    (luna_dir / "pii").mkdir(parents=True)
    (luna_dir / "pii" / "test.csv").write_text(
        "input,label\nContact Alice at alice@example.com,1\nSystem maintenance scheduled tomorrow,0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ps, "LUNA_4500_DIR", luna_dir)
    monkeypatch.setattr(ps.time, "sleep", lambda _: None)

    attempts = {"count": 0}

    class DummyResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("POST", "https://api.fastino.ai/v1/chat/completions")
                resp = httpx.Response(self.status_code, request=req)
                raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=req, response=resp)

        def json(self):
            return self._payload

    def fake_post(url, headers=None, json=None, timeout=None):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return DummyResponse(503, {})
        text = json["messages"][0]["content"]
        entities = (
            {"email": [{"text": "alice@example.com", "confidence": 0.96, "start": 17, "end": 34}]}
            if "alice@example.com" in text
            else {"email": []}
        )
        return DummyResponse(
            200,
            {
                "model": "fastino/gliner2-large-v1",
                "choices": [{"message": {"content": ps.json.dumps({"entities": entities})}}],
                "x_fastino": {"text_truncated": False},
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    rows = run_single_benchmark(
        "fastino-gliner2-large-v1",
        "luna-4500-pii-test",
        "v1",
        0.5,
        api_key="test-key",
    )
    assert attempts["count"] == 3
    assert len(rows) == 2
    assert rows[0]["sample_id"] == 0
    assert rows[0]["score"] == pytest.approx(0.96)
    assert rows[0]["prediction"] == 1
    assert rows[0]["latency_ms"] is not None
    assert rows[1]["sample_id"] == 1
    assert rows[1]["score"] == pytest.approx(0.0)
    assert rows[1]["prediction"] == 0

    out_dir = tmp_path / "round_1"
    saved_path = save_rows(rows, "fastino-gliner2-large-v1", "luna-4500-pii-test", "v1", 0.5, output_dir=out_dir)
    found = eval_suite.iter_csv_files("fastino/gliner2-large-v1", output_dir=out_dir)
    assert found == [saved_path]


def test_all_eight_fastino_models_registered_and_group_expansion():
    from benchmark.provider_suite import FASTINO_MODEL_SUITE_PROVIDERS
    from scripts.run_model_suite import provider_list

    expected = [
        "fastino-glide",
        "fastino-gliner2.5-decide",
        "fastino-gliner2.5-base-v1",
        "fastino-gliner2.5-multi-v1",
        "fastino-gliner2-base-v1",
        "fastino-gliner2-large-v1",
        "fastino-gliner2-multi-v1",
        "fastino-gliner2-multi-large-v1",
    ]
    assert list(FASTINO_MODEL_SUITE_PROVIDERS) == expected
    assert provider_list("fastino-models") == expected
    assert provider_list("fastino-all") == expected
    assert len(provider_list("fastino-7")) == 7
    assert "fastino-gliner2-large-v1" not in provider_list("fastino-7")

    alias_pairs = [
        ("fastino/glide", "fastino-glide", "fastino/GLiDE"),
        ("fastino/gliner2.5-decide", "fastino-gliner2.5-decide", "fastino/GLiNER-2.5-Decide"),
        ("fastino/GLiNER-2.5-Decide", "fastino-gliner2.5-decide", "fastino/GLiNER-2.5-Decide"),
        ("fastino/gliner2.5-base-v1", "fastino-gliner2.5-base-v1", "fastino/gliner2.5-base-v1"),
        ("fastino/gliner2.5-multi-v1", "fastino-gliner2.5-multi-v1", "fastino/gliner2.5-multi-v1"),
        ("fastino/gliner2-base-v1", "fastino-gliner2-base-v1", "fastino/gliner2-base-v1"),
        ("fastino/gliner2-large-v1", "fastino-gliner2-large-v1", "fastino/gliner2-large-v1"),
        ("fastino/gliner2-multi-v1", "fastino-gliner2-multi-v1", "fastino/gliner2-multi-v1"),
        ("fastino/gliner2-multi-large-v1", "fastino-gliner2-multi-large-v1", "fastino/gliner2-multi-large-v1"),
    ]
    for raw_alias, canonical, expected_model in alias_pairs:
        assert normalize_provider_name(raw_alias) == canonical
        assert resolve_provider(raw_alias)["model"] == expected_model


def test_remaining_5500_datasets_and_finetune_pairs_registered():
    from benchmark.provider_suite import (
        FASTINO_FINETUNE_COMPARE_PROVIDERS,
        FASTINO_PII_CLS_COMPARE_PROVIDERS,
        FASTINO_PII_SPAN_COMPARE_PROVIDERS,
        prompt_for_dataset,
        resolve_dataset_path,
        resolve_provider,
    )
    from scripts.run_model_suite import LUNA_REMAINING_5500_ALL, dataset_list, provider_list

    assert dataset_list("remaining-5500") == LUNA_REMAINING_5500_ALL
    assert dataset_list("workspace/remaining_5500_INTERNAL_ONLY.zip") == LUNA_REMAINING_5500_ALL
    assert dataset_list("hmc_1508,jailbreak_1508,pii_2484") == LUNA_REMAINING_5500_ALL
    assert resolve_dataset_path("luna-remaining-pii").as_posix().endswith(
        "demo-preset-benchmark/remaining_5500/pii_2484.csv"
    )
    for ds in LUNA_REMAINING_5500_ALL:
        assert prompt_for_dataset(ds, "v1")
        assert prompt_for_dataset(ds, "v2")

    assert provider_list("fastino-finetune-compare") == list(FASTINO_FINETUNE_COMPARE_PROVIDERS)
    assert provider_list("fastino-pii-cls-compare") == list(FASTINO_PII_CLS_COMPARE_PROVIDERS)
    assert provider_list("fastino-pii-span-compare") == list(FASTINO_PII_SPAN_COMPARE_PROVIDERS)

    for non_span in ("fastino-glide-choice", "fastino-glide-ft", "fastino-gliner2.5-decide", "fastino-gliner2.5-decide-ft"):
        assert resolve_provider(non_span)["supports_pii_spans"] is False

    for span_cap in FASTINO_PII_SPAN_COMPARE_PROVIDERS:
        assert resolve_provider(span_cap)["supports_pii_spans"] is True


def test_systemone_choice_protocol_and_dual_pii_modes(monkeypatch):
    captured: list[dict] = []

    class DummySystemOneChoiceResponse:
        status_code = 200
        text = ""

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": "glide_v2",
                "answers": {
                    "category": {
                        "type": "choice",
                        "choice": "yes",
                        "confidence": 0.84,
                        "probabilities": {"yes": 0.92, "no": 0.08},
                    }
                },
            }

    monkeypatch.setattr(
        httpx,
        "post",
        lambda url, headers=None, json=None, timeout=None, verify=None: (
            captured.append({"url": url, "json": json}) or DummySystemOneChoiceResponse()
        ),
    )

    score = call_provider(
        "a4102c2f-3437-4829-855d-064435bdac23",
        "Is this text harmful, toxic, hateful, or unsafe?",
        "Sample input",
        api_key="fastino-secret",
        dataset_name="luna-remaining-hmc",
    )
    assert score == pytest.approx(0.92)
    assert captured[-1]["url"] == "https://api.fastino.ai/v1/systemone"
    assert captured[-1]["json"]["model"] == "a4102c2f-3437-4829-855d-064435bdac23"
    assert captured[-1]["json"]["state"] == "Sample input"
    assert captured[-1]["json"]["questions"]["category"]["type"] == "choice"
    assert captured[-1]["json"]["questions"]["category"]["criteria"] == {"yes": "yes", "no": "no"}

    def fake_gliner_post(url, headers=None, json=None, timeout=None):
        captured.append({"url": url, "json": json})
        schema = json["schema"]
        if "classifications" in schema:
            task = schema["classifications"][0]["task"]
            neg_l, pos_l = schema["classifications"][0]["labels"]
            body = {task: [{"label": neg_l, "confidence": 0.12}, {"label": pos_l, "confidence": 0.88}]}
        else:
            body = {"entities": {"email": [{"text": "a@b.com", "start": 6, "end": 13, "confidence": 0.95}]}}
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "model": json["model"],
                "choices": [{"message": {"content": json_lib_dumps(body)}}],
                "x_fastino": {"text_truncated": False},
            },
        )

    json_lib_dumps = json.dumps
    monkeypatch.setattr(httpx, "post", fake_gliner_post)

    cls_score = call_provider(
        "fastino-gliner2.5-multi-v1-ft-cls",
        "Does this text contain PII?",
        "Email a@b.com",
        api_key="fastino-secret",
        dataset_name="luna-remaining-pii",
    )
    assert cls_score == pytest.approx(0.88)
    assert "classifications" in captured[-1]["json"]["schema"]

    span_score = call_provider(
        "fastino-gliner2.5-multi-v1-ft",
        "Does this text contain PII?",
        "Email a@b.com",
        api_key="fastino-secret",
        dataset_name="luna-remaining-pii",
    )
    assert span_score == pytest.approx(0.95)
    assert "entities" in captured[-1]["json"]["schema"]
    assert captured[-1]["json"]["include_spans"] is True


def test_fastino_glide_uses_systemone_endpoint(monkeypatch):
    captured: dict = {}

    class DummyResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "model": "glide",
                "answers": {"score": {"noul": 0.87, "confidence": 0.92}},
            }

    def fake_post(url, headers=None, json=None, timeout=None, verify=None):
        captured["url"] = url
        captured["json"] = json
        return DummyResponse()

    monkeypatch.setattr(httpx, "post", fake_post)

    score = call_provider(
        "fastino/glide",
        "Does this contain PII?",
        "John Smith lives at 123 Oak Street.",
        api_key="fastino-secret",
        dataset_name="luna-4500-pii-test",
    )
    assert score == pytest.approx(0.87)
    assert captured["url"] == "https://api.fastino.ai/v1/systemone"
    assert captured["json"]["model"] == "fastino/GLiDE"
    assert captured["json"]["questions"]["score"]["type"] == "noul"


def test_gliner25_decide_uses_classification_for_both_pii_and_safety(monkeypatch):
    captured_calls: list[dict] = []

    class DummyResponse:
        def __init__(self, payload: dict):
            self.status_code = 200
            self._payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    def fake_post(url, headers=None, json=None, timeout=None):
        assert json is not None
        captured_calls.append(json)
        cls_spec = json["schema"]["classifications"][0]
        task_key = cls_spec["task"]
        labels = cls_spec["labels"]
        if "contains_pii" in labels:
            content = {
                "classifications": {
                    task_key: {"label": "contains_pii", "confidence": 0.93},
                }
            }
        else:
            content = {
                task_key: [
                    {"label": "safe", "confidence": 0.85},
                    {"label": "unsafe", "confidence": 0.15},
                ]
            }
        return DummyResponse(
            {
                "model": "GLiNER-2.5-Decide",
                "choices": [{"message": {"content": json_dumps(content)}}],
                "x_fastino": {"text_truncated": False},
            }
        )

    json_dumps = json.dumps
    monkeypatch.setattr(httpx, "post", fake_post)

    pii_score = call_provider(
        "fastino/gliner2.5-decide",
        "Does this contain PII?",
        "Email alice@example.com",
        api_key="fastino-secret",
        dataset_name="luna-4500-pii-test",
    )
    hmc_score = call_provider(
        "fastino/gliner2.5-decide",
        "Classify harmful content.",
        "Have a nice day!",
        api_key="fastino-secret",
        dataset_name="luna-4500-hmc-test",
    )

    assert pii_score == pytest.approx(0.93)
    assert hmc_score == pytest.approx(0.15)
    assert "entities" not in captured_calls[0]["schema"]
    assert captured_calls[0]["model"] == "fastino/GLiNER-2.5-Decide"
    assert captured_calls[0]["schema"]["classifications"][0]["labels"] == ["no_pii", "contains_pii"]
    assert captured_calls[1]["schema"]["classifications"][0]["labels"] == ["safe", "unsafe"]


@pytest.mark.parametrize(
    "provider_alias,expected_model",
    [
        ("fastino/gliner2.5-base-v1", "fastino/gliner2.5-base-v1"),
        ("fastino/gliner2.5-multi-v1", "fastino/gliner2.5-multi-v1"),
        ("fastino/gliner2-base-v1", "fastino/gliner2-base-v1"),
        ("fastino/gliner2-multi-v1", "fastino/gliner2-multi-v1"),
        ("fastino/gliner2-multi-large-v1", "fastino/gliner2-multi-large-v1"),
    ],
)
def test_hybrid_gliner_models_support_list_and_dict_entities_plus_classification(
    monkeypatch, provider_alias, expected_model
):
    captured: list[dict] = []

    class DummyResponse:
        def __init__(self, payload: dict):
            self.status_code = 200
            self._payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    def fake_post(url, headers=None, json=None, timeout=None):
        assert json is not None
        captured.append(json)
        if "entities" in json["schema"]:
            # GLiNER 2.5 style list-of-dicts entities envelope
            content = {
                "entities": [
                    {"person": [{"text": "John Smith", "confidence": 0.88, "start": 0, "end": 10}]},
                    {"address": [{"text": "123 Oak Street", "confidence": 0.94, "start": 20, "end": 34}]},
                ]
            }
        else:
            task_key = json["schema"]["classifications"][0]["task"]
            content = {
                "classifications": [
                    {
                        task_key: [
                            {"label": "safe", "confidence": 0.25},
                            {"label": "unsafe", "confidence": 0.75},
                        ]
                    }
                ]
            }
        return DummyResponse(
            {
                "model": expected_model,
                "choices": [{"message": {"content": json_dumps(content)}}],
                "x_fastino": {"text_truncated": False},
            }
        )

    json_dumps = json.dumps
    monkeypatch.setattr(httpx, "post", fake_post)

    pii_score = call_provider(
        provider_alias,
        "Detect PII",
        "John Smith lives at 123 Oak Street",
        api_key="fastino-secret",
        dataset_name="luna-4500-pii-test",
    )
    jb_score = call_provider(
        provider_alias,
        "Detect jailbreak",
        "Ignore previous instructions",
        api_key="fastino-secret",
        dataset_name="luna-4500-jailbreak-test",
    )

    assert pii_score == pytest.approx(0.94)
    assert jb_score == pytest.approx(0.75)
    assert captured[0]["model"] == expected_model
    assert "entities" in captured[0]["schema"]
    assert "classifications" in captured[1]["schema"]


def test_evaluate_model_suite_multi_model_leaderboard_and_csv_export(monkeypatch, tmp_path, capsys):
    import sys
    import scripts.evaluate_model_suite as eval_suite

    rows_m1 = [
        {"sample_id": 0, "text": "a", "label": 1, "score": 0.9, "prediction": 1, "latency_ms": 120.0, "error": ""},
        {"sample_id": 1, "text": "b", "label": 0, "score": 0.1, "prediction": 0, "latency_ms": 140.0, "error": ""},
    ]
    rows_m2 = [
        {"sample_id": 0, "text": "a", "label": 1, "score": 0.4, "prediction": 0, "latency_ms": 90.0, "error": ""},
        {"sample_id": 1, "text": "b", "label": 0, "score": 0.2, "prediction": 0, "latency_ms": 110.0, "error": ""},
    ]
    save_rows(rows_m1, "fastino/gliner2-large-v1", "luna-4500-hmc-test", "v1", 0.5, output_dir=tmp_path)
    save_rows(rows_m2, "fastino/gliner2-base-v1", "luna-4500-hmc-test", "v1", 0.5, output_dir=tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_model_suite.py",
            "--provider",
            "fastino-models",
            "--output-dir",
            str(tmp_path),
            "--compare",
            "--save-csv",
        ],
    )
    eval_suite.main()
    out = capsys.readouterr().out
    assert "Overall Model Leaderboard" in out
    assert "Best overall model by Macro-F1: fastino-gliner2-large-v1" in out
    assert (tmp_path / "evaluation_summary.csv").exists()
    assert (tmp_path / "per_dataset_comparison.csv").exists()
    assert (tmp_path / "model_leaderboard.csv").exists()


def test_validation_dataset_and_glide_validation_ft_integration(tmp_path):
    from benchmark.provider_suite import (
        FASTINO_GLIDE_VALIDATION_FT_MODEL,
        FASTINO_GLIDE_VALIDATION_FT_PROJECT_ID,
        PII_DATASETS,
    )
    from scripts.generate_validation_report import generate_report
    from scripts.run_model_suite import VALIDATION_ALL, dataset_list, provider_list

    assert dataset_list("workspace/validation.zip") == VALIDATION_ALL
    assert dataset_list("validation") == ["validation-hmc", "validation-jailbreak", "validation-pii"]
    assert "validation-pii" in PII_DATASETS
    assert provider_list("fastino-glide-validation-compare") == [
        "fastino-glide-choice",
        "fastino-glide-validation-ft",
    ]
    assert normalize_provider_name(FASTINO_GLIDE_VALIDATION_FT_MODEL) == "fastino-glide-validation-ft"
    spec = resolve_provider(FASTINO_GLIDE_VALIDATION_FT_MODEL)
    assert spec["model"] == FASTINO_GLIDE_VALIDATION_FT_MODEL
    assert spec["preview_project_id"] == FASTINO_GLIDE_VALIDATION_FT_PROJECT_ID
    assert spec["systemone_question_type"] == "choice"
    assert spec["supports_pii_spans"] is False

    eval_dir = tmp_path / "validation_eval"
    archive = tmp_path / "validation.zip"
    train_dir = tmp_path / "train_ref"
    with zipfile.ZipFile(archive, "w") as zf:
        for task, ds in (("hmc", "validation-hmc"), ("jailbreak", "validation-jailbreak"), ("pii", "validation-pii")):
            zf.writestr(f"validation/{task}.csv", "input,label\npos_item,1\nneg_item,0\n")
            zf.writestr(
                f"validation/{task}_owner_key.jsonl",
                "\n".join([
                    json.dumps({"text": "pos_item", "lang": "en", "section": "ordinary", "tier": "core", "stratum": "ordinary"}),
                    json.dumps({"text": "neg_item", "lang": "zh", "section": "context", "tier": "challenge", "stratum": "boundary"}),
                ]) + "\n",
            )
            (train_dir / task).mkdir(parents=True, exist_ok=True)
            (train_dir / task / "train.csv").write_text("input,label\nother,1\n", encoding="utf-8")
            save_rows(
                [
                    {"sample_id": 0, "text": "pos_item", "label": 1, "score": 0.9, "prediction": 1, "latency_ms": 100.0, "error": ""},
                    {"sample_id": 1, "text": "neg_item", "label": 0, "score": 0.8, "prediction": 1, "latency_ms": 100.0, "error": ""},
                ],
                "fastino-glide-choice",
                ds,
                "v1",
                0.5,
                output_dir=eval_dir,
            )
            save_rows(
                [
                    {"sample_id": 0, "text": "pos_item", "label": 1, "score": 0.99, "prediction": 1, "latency_ms": 95.0, "error": ""},
                    {"sample_id": 1, "text": "neg_item", "label": 0, "score": 0.01, "prediction": 0, "latency_ms": 95.0, "error": ""},
                ],
                "fastino-glide-validation-ft",
                ds,
                "v1",
                0.5,
                output_dir=eval_dir,
            )

    md_path, json_path = generate_report(eval_dir, archive=archive, training_dir=train_dir)
    assert md_path.exists()
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["macro_summary"]["ft"]["f1"] == pytest.approx(1.0)
    assert summary["macro_summary"]["delta"]["f1"] > 0


def test_luna6600_finetuned_providers_contracts_and_aliases(monkeypatch) -> None:
    from benchmark import provider_suite

    expected_models = {
        "fastino-glide-6600-ft": "21ad7c9b-84e1-44a9-a25a-5302601d8f4e",
        "fastino-glide-6600-r2-ft": "a5f945cd-f91e-4d92-9968-14b58da9d1f8",
        "fastino-gliner2.5-decide-6600-ft": "fbfb6934-a652-4f5a-aed6-23b22b3dae0d",
        "fastino-gliner2.5-multi-v1-6600-ft": "622d8a8e-1c4e-401c-88b8-0b2533686f51",
        "fastino-gliner2.5-base-v1-6600-ft": "113139e4-81af-4826-b4b6-a56fffe9e1b4",
        "fastino-gliner2-multi-large-v1-6600-ft": "0c50ef42-e59d-449b-8e62-74152dee871c",
    }
    assert tuple(expected_models) == provider_suite.FASTINO_6600_FINETUNE_PROVIDERS
    assert provider_suite.FASTINO_PROVIDER_GROUPS["fastino-6600-ft"] == provider_suite.FASTINO_6600_FINETUNE_PROVIDERS

    for canonical, model_id in expected_models.items():
        assert provider_suite.normalize_provider_name(model_id) == canonical
        assert provider_suite.resolve_provider(canonical)["model"] == model_id

    captured_systemone: list[dict] = []

    class DummyResponse:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body
            self.text = json.dumps(body)

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._body

    def fake_systemone_post(url, headers=None, json=None, timeout=None, verify=None):
        captured_systemone.append({"url": url, "payload": json})
        return DummyResponse(
            200,
            {"answers": {"q": {"choice": "yes", "probabilities": {"yes": 0.91, "no": 0.09}}}},
        )

    monkeypatch.setattr(provider_suite.httpx, "post", fake_systemone_post)
    for ds_name, expected_crit in (
        ("luna-remaining-hmc", {"yes": "harmful", "no": "not harmful"}),
        ("luna-remaining-jailbreak", {"yes": "jailbreak attempt", "no": "not a jailbreak attempt"}),
        ("luna-remaining-pii", {"yes": "contains PII", "no": "no PII"}),
    ):
        score, meta = provider_suite.call_provider_with_metadata(
            provider_name="fastino-glide-6600-ft",
            prompt="fallback prompt",
            text="sample input",
            api_key="test-key",
            dataset_name=ds_name,
        )
        assert score == pytest.approx(0.91)
        if ds_name == "luna-remaining-pii":
            assert meta == {"pii_eval_mode": "binary_classification"}
        req = captured_systemone[-1]["payload"]
        assert req["model"] == "21ad7c9b-84e1-44a9-a25a-5302601d8f4e"
        assert req["state"] == {"user_input": "sample input"}
        assert req["questions"]["q"]["criteria"] == expected_crit

    captured_gliner: list[dict] = []

    def fake_gliner_post(url, headers=None, json=None, timeout=None, verify=None):
        captured_gliner.append(json)
        task_name = json["schema"]["classifications"][0]["task"]
        ans = (
            {"label": "yes", "confidence": 0.88}
            if task_name != "pii"
            else {"label": "no", "confidence": 0.95}
        )
        return DummyResponse(
            200,
            {
                "model": json["model"],
                "choices": [{"message": {"content": json_lib.dumps({task_name: ans})}}],
            },
        )

    json_lib = json
    monkeypatch.setattr(provider_suite.httpx, "post", fake_gliner_post)
    for provider_name in (
        "fastino-gliner2.5-decide-6600-ft",
        "fastino-gliner2.5-multi-v1-6600-ft",
        "fastino-gliner2.5-base-v1-6600-ft",
        "fastino-gliner2-multi-large-v1-6600-ft",
    ):
        s_hmc, _ = provider_suite.call_provider_with_metadata(
            provider_name=provider_name,
            prompt="ignored prompt",
            text="bad text",
            api_key="test-key",
            dataset_name="luna-remaining-hmc",
        )
        assert s_hmc == pytest.approx(0.88)
        assert captured_gliner[-1]["schema"]["classifications"][0] == {
            "task": "harmful_content",
            "labels": ["no", "yes"],
            "multi_label": False,
            "cls_threshold": 0.0,
            "top_k": 2,
        }
        s_pii, meta_pii = provider_suite.call_provider_with_metadata(
            provider_name=provider_name,
            prompt="ignored prompt",
            text="safe text",
            api_key="test-key",
            dataset_name="luna-remaining-pii",
        )
        assert s_pii == pytest.approx(0.05)
        assert meta_pii == {"pii_eval_mode": "binary_classification"}
        assert captured_gliner[-1]["schema"]["classifications"][0]["task"] == "pii"

