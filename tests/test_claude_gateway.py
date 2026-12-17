"""The Claude provider behind a gateway that only takes a Bearer token (e.g. the Databricks AI Gateway)."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_log_analyzer.providers.claude import ClaudeProvider

ANSWER = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn", "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


class FakeGateway:
    """Records each request's headers and body; answers 200 with `answer`, or 401 when status=401."""

    def __init__(self, status=200, answer=ANSWER):
        self.requests = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                gateway.requests.append((dict(self.headers), json.loads(body)))
                payload = answer if status == 200 else {"error_code": 401, "message": "Credential was not sent"}
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in [n for n in os.environ if n.startswith("ANTHROPIC_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def gateway(monkeypatch):
    gw = FakeGateway()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", gw.url)
    yield gw
    gw.close()


def lower_keys(headers):
    return {k.lower(): v for k, v in headers.items()}


def test_an_auth_token_goes_out_as_the_bearer(gateway, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-token")

    answer = ClaudeProvider(api_key="gateway-token", max_retries=0).make_request("m", "hi")

    headers, _ = gateway.requests[0]
    assert answer == "ok"
    assert lower_keys(headers)["authorization"] == "Bearer gateway-token"
    assert "x-api-key" not in lower_keys(headers)


def test_an_auth_token_alone_is_enough(gateway, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-token")

    assert ClaudeProvider(api_key=None, max_retries=0).make_request("m", "hi") == "ok"


def test_an_api_key_alone_still_reaches_the_api(gateway):
    answer = ClaudeProvider(api_key="sk-ant-key", max_retries=0).make_request("m", "hi")

    headers = lower_keys(gateway.requests[0][0])
    # SDK < 2 sends it as X-Api-Key, SDK >= 2 as a Bearer.
    assert answer == "ok"
    assert "sk-ant-key" in (headers.get("x-api-key", ""), headers.get("authorization", "").removeprefix("Bearer "))


def test_the_request_carries_no_sampling_parameters(gateway, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-token")

    ClaudeProvider(max_retries=0).make_request("m", "hi")

    _, body = gateway.requests[0]
    assert not {"temperature", "top_p", "top_k"} & body.keys()


def test_the_cli_reports_a_failed_analysis_instead_of_no_failures(tmp_path):
    gw = FakeGateway(status=401)
    log = tmp_path / "build.log"
    log.write_text("compiling\nerror CS0103: The name 'missingArgument' does not exist\nBuild failed\n")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}, "ANTHROPIC_BASE_URL": gw.url, "ANTHROPIC_AUTH_TOKEN": "bad-token"}
    try:
        run = subprocess.run(
            [sys.executable, "-m", "llm_log_analyzer.analyze_log", "--quiet", "--provider", "claude",
             "-o", str(tmp_path / "out"), str(log)],
            env=env, capture_output=True, text=True, timeout=120,
        )
    finally:
        gw.close()

    assert gw.requests, "the analyzer never reached the gateway"
    assert run.returncode == 2
    assert "No significant failures" not in run.stdout
    assert "Analysis failed" in run.stderr


def test_the_answer_is_the_text_after_a_thinking_block(monkeypatch):
    gw = FakeGateway(answer={**ANSWER, "content": [
        {"type": "thinking", "thinking": "the log shows a compile error", "signature": "sig"},
        {"type": "text", "text": "Root cause: compile error"},
    ]})
    monkeypatch.setenv("ANTHROPIC_BASE_URL", gw.url)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-token")
    try:
        assert ClaudeProvider()._make_api_request("m", "log") == "Root cause: compile error"
    finally:
        gw.close()


def test_token_usage_adds_up_per_model(monkeypatch):
    gw = FakeGateway(answer={**ANSWER, "usage": {"input_tokens": 120, "output_tokens": 30, "cache_read_input_tokens": 10}})
    monkeypatch.setenv("ANTHROPIC_BASE_URL", gw.url)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "gateway-token")
    try:
        provider = ClaudeProvider(max_retries=0)
        provider.make_request("haiku", "chunk 1")
        provider.make_request("haiku", "chunk 2")
        provider.make_request("sonnet", "aggregate")
    finally:
        gw.close()

    assert provider.token_usage == {
        "haiku": {"input_tokens": 240, "output_tokens": 60, "cache_read_input_tokens": 20},
        "sonnet": {"input_tokens": 120, "output_tokens": 30, "cache_read_input_tokens": 10},
    }


def test_the_cli_writes_token_usage_into_the_analysis(tmp_path):
    verdict = json.dumps({"root_cause": "compile error", "relevant_lines": ["error CS0103"], "confidence": 0.9,
                          "action_suggestion": "fix it", "human_summary": "compile error"})
    gw = FakeGateway(answer={**ANSWER, "content": [{"type": "text", "text": verdict}],
                             "usage": {"input_tokens": 100, "output_tokens": 20}})
    log = tmp_path / "build.log"
    log.write_text("compiling\nerror CS0103: The name 'missingArgument' does not exist\nBuild failed\n")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}, "ANTHROPIC_BASE_URL": gw.url, "ANTHROPIC_AUTH_TOKEN": "token"}
    try:
        subprocess.run(
            [sys.executable, "-m", "llm_log_analyzer.analyze_log", "--quiet", "--provider", "claude",
             "--chunk-model", "haiku", "--aggregation-model", "sonnet", "-o", str(tmp_path / "out"), str(log)],
            env=env, capture_output=True, text=True, timeout=120,
        )
    finally:
        gw.close()

    usage = json.loads((tmp_path / "out" / "analysis.json").read_text())["token_usage"]
    # A log this short skips the chunk step, so only the aggregation model answers.
    assert usage == {"sonnet": {"input_tokens": 100, "output_tokens": 20}}


def test_a_quality_gate_marker_survives_the_filter_far_from_any_error():
    from llm_log_analyzer.analyze_log import LogProcessor, ALWAYS_KEEP_RE
    import re
    marker = "##jenkins[message text='Estimated store size larger than 156237824' status='WARNING']"
    lines = [f"build step {i}" for i in range(2000)]
    lines[100] = marker
    lines[1990] = "ERROR: Job failed: exit code 3"
    keep = LogProcessor(filter_patterns=[], filter_keywords_regex=re.compile(r"\b(error)\b", re.I)).filter_relevant_lines(lines, 5)
    assert any(marker in line for line in keep)
    assert ALWAYS_KEEP_RE.search("🚦 Failed check: Estimated store size larger than 1")
    assert not ALWAYS_KEEP_RE.search("##jenkins[buildStatisticValue key='x' value='1']")
