import httpx
import pytest
from legalrag.generation.client import OpenRouterClient, OpenRouterError
from legalrag.generation.prompts import build_legal_messages

MESSAGES = build_legal_messages("Explain Article 21", [{"text": "Protection of life and personal liberty."}])

def make(responses):
    calls = []
    def handler(request):
        calls.append(request)
        content, reason = responses.pop(0)
        return httpx.Response(200, json={"choices": [{"finish_reason": reason, "message": {"content": content}}]})
    client = OpenRouterClient({"generation": {"model": "primary:free", "fallback_model": "fallback:free"}}, api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client, calls

@pytest.mark.parametrize("bad,reason", [("## Answer\nUnfinished", "length"), ("I will review the passages first.", "stop"), ("## Answer\nsource_doc: 123", "stop")])
def test_reject_bad_completion_and_use_fallback(bad, reason):
    client, calls = make([(bad, reason), ("## Answer\nThe passage protects liberty. [S1]", "stop")])
    assert client.generate(MESSAGES).startswith("## Answer\nThe passage")
    assert len(calls) == 2

def test_no_invalid_answer_when_both_fail():
    client, _ = make([("Planning...", "stop"), ("## Answer\nPartial", "length")])
    with pytest.raises(OpenRouterError):
        client.generate(MESSAGES)

def test_prompt_requires_final_answer():
    assert "Start exactly" in MESSAGES[0]["content"]
    assert "return only the final answer" in MESSAGES[-1]["content"]
