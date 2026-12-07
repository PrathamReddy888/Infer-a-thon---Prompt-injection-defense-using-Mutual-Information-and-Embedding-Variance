"""The SIEEncoder REST path is checked against an in-process stub that enforces the request
schema of sie-server 0.11.6 (EncodeRequest: items + params{output_types, output_dtype,
instruction, options}); JSON is negotiated through the Accept header."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from mine_guard.encoders import SIEEncoder


class _Stub(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):  # silence
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        _Stub.seen.append({"path": self.path, "accept": self.headers.get("Accept"), "auth": self.headers.get("Authorization"), "body": body})
        if not self.path.startswith("/v1/encode/") or self.path.rsplit("/", 1)[-1] not in (
            "bge-large-en-v1.5",
            "bge-m3",
        ):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.headers.get("Accept") != "application/json":
            self.send_response(406)
            self.end_headers()
            return
        items = body["items"]
        params = body.get("params") or {}
        assert params["output_types"] == ["dense"]
        assert params["output_dtype"] == "float32"
        is_query = bool((params.get("options") or {}).get("is_query"))
        out = []
        for i, item in enumerate(items):
            values = [float(len(item["text"]) % 7), 1.0, 0.0, 0.0]
            if is_query:
                values = [1.0, float(i), 0.0, 0.0]
            out.append({"id": item.get("id", f"i{i}"), "dense": {"dims": 4, "dtype": "float32", "values": values}})
        payload = json.dumps({"model": self.path.rsplit("/", 1)[-1], "items": out, "timing": {}, "usage": {}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture()
def stub():
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Stub.seen = []
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    thread.join(timeout=5)


def test_rest_contract_and_normalisation(stub, monkeypatch):
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    enc = SIEEncoder("BAAI/bge-large-en-v1.5", base_url=stub, api_key="sk-sie-test", use_sdk=False)
    assert enc.name == "sie:BAAI/bge-large-en-v1.5"
    docs = enc.embed(["a", "longer text"])
    query = enc.embed(["a"], is_query=True)
    assert docs.shape == (2, 4) and query.shape == (1, 4)
    assert enc.dim == 4
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0) and np.allclose(np.linalg.norm(query), 1.0)
    assert not np.allclose(docs[0], query[0]), "the is_query flag must reach the server"
    assert np.allclose(docs[0], [1 / np.sqrt(2), 1 / np.sqrt(2), 0, 0])
    assert np.allclose(docs[1], [4 / np.sqrt(17), 1 / np.sqrt(17), 0, 0])  # 'longer text' has 11 chars
    seen = _Stub.seen
    assert all(s["path"] == "/v1/encode/BAAI/bge-large-en-v1.5" for s in seen)
    assert all(s["accept"] == "application/json" for s in seen)
    assert all(s["auth"] == "Bearer sk-sie-test" for s in seen)
    assert all(s["body"]["items"] and "text" in s["body"]["items"][0] for s in seen)
    # Three requests: the dimension probe (document), the document batch, the query batch.
    assert [bool(s["body"]["params"]["options"]["is_query"]) for s in seen] == [False, False, True]
    assert all(s["body"]["params"]["instruction"] is None for s in seen)


def test_memoisation_and_default_endpoint(stub, monkeypatch):
    monkeypatch.delenv("SIE_API_KEY", raising=False)
    monkeypatch.delenv("SIE_BASE_URL", raising=False)
    enc = SIEEncoder("BAAI/bge-m3", base_url=stub, use_sdk=False)
    a = enc.embed(["same text"])
    assert len(_Stub.seen) == 2, "one dimension probe, then one batch"
    b = enc.embed(["same text"])
    assert np.array_equal(a, b) and len(_Stub.seen) == 2, "the second call is served from the memo"
    assert enc.embed([], is_query=True).shape == (0, 4)
    local = SIEEncoder("BAAI/bge-m3", use_sdk=False)
    assert local.base_url == "http://localhost:8080"
    monkeypatch.setenv("SIE_API_KEY", "sk-sie-env")
    cloud = SIEEncoder("BAAI/bge-m3", use_sdk=False)
    assert cloud.base_url == "https://api.superlinked.com" and cloud.api_key == "sk-sie-env"


def test_http_errors_propagate(stub):
    from httpx import HTTPError

    enc = SIEEncoder("unknown/model", base_url=stub, use_sdk=False)
    with pytest.raises(HTTPError):
        enc.embed(["x"])
