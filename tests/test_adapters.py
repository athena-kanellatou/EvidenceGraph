import json

import httpx
import pytest
from pydantic import ValidationError

from agent.llm import JsonLLM
from agent.state import Prediction
from agent.tools import EuropePMCRetriever, LocalRetriever


def test_llm_output_is_schema_validated(monkeypatch):
    def post(url, **kwargs):
        assert url == "https://model.example/v1/chat/completions"
        assert kwargs["json"]["temperature"] == 0
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [
                    {"message": {"content": json.dumps({"label": "invented", "probabilities": [1, 0, 0]})}}
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(ValidationError):
        JsonLLM("model", "https://model.example/v1").structured("Classify.", {}, Prediction)


def test_europe_pmc_core_abstract_and_cache(monkeypatch, tmp_path):
    calls = []

    def get(url, **kwargs):
        calls.append(kwargs)
        assert "OPEN_ACCESS:Y" in kwargs["params"]["query"]
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={
                "resultList": {
                    "result": [
                        {
                            "source": "MED",
                            "id": "123",
                            "title": "Trial",
                            "abstractText": "<p>No effect &amp; no change.</p>",
                        }
                    ]
                }
            },
        )

    monkeypatch.setattr(httpx, "get", get)
    retriever = EuropePMCRetriever(tmp_path)
    first = retriever("test", 1, "MED:123")
    assert first[0]["text"] == "No effect & no change."
    assert first[0]["kind"] == "abstract"
    assert first == retriever("test", 1, "MED:123")
    assert len(calls) == 1
    assert "EXT_ID:123" in calls[0]["params"]["query"]


def test_explicit_local_source_bypasses_lexical_overlap(tmp_path):
    path = tmp_path / "corpus.jsonl"
    path.write_text(
        json.dumps(
            {
                "source_id": "a",
                "title": "Biomaterials",
                "text": "Nanotechnology.",
                "url": "https://example.org",
                "kind": "abstract",
            }
        )
        + "\n"
    )
    sources = LocalRetriever(path)("Different terminology", 1, "a")
    assert sources[0]["source_id"] == "a"


def test_api_network_error_is_not_silently_substituted(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise httpx.ConnectError("network unavailable")

    monkeypatch.setattr(httpx, "get", fail)
    with pytest.raises(httpx.ConnectError):
        EuropePMCRetriever(tmp_path)("trial", 1)
