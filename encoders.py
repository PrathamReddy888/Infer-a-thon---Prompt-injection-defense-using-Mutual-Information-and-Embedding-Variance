"""Encoders turn the query and the spans into unit vectors.

Three implementations share one interface:

* :class:`SentenceTransformerEncoder` runs the paper's encoder (BAAI/bge-large-en-v1.5) locally.
* :class:`SIEEncoder` asks a Superlinked Inferencing Engine (Serverless or self-hosted).
* :class:`HashingEncoder` is a dependency-free lexical stand-in for tests and offline demos.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

DEFAULT_ENCODER = "BAAI/bge-large-en-v1.5"
SIE_DEFAULT_ENCODER = "BAAI/bge-large-en-v1.5"
#: BGE's retrieval instruction for the query side. The paper does not use it, so it is off by default.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_STOPWORDS = frozenset(
    """a an the and or but if then else of to in on at by for with from as is are was were be been
    being this that these those it its into about over under again further once here there when where
    why how all any both each few more most other some such no nor not only own same so than too very
    can will just should now i me my we our you your he him his she her they them their what which who
    whom do does did doing have has had having would could may might must shall am s t d ll re ve y""".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def unit_rows(x: np.ndarray) -> np.ndarray:
    """Return `x` as a float64 matrix whose rows have unit L2 norm (zero rows stay zero)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 1e-12)


@runtime_checkable
class Encoder(Protocol):
    """Anything that maps texts to unit vectors of a fixed dimension."""

    name: str

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str], *, is_query: bool | Sequence[bool] = False) -> np.ndarray:
        """Return an array of shape (len(texts), dim). `is_query` flags texts that are queries."""


def _flags(is_query: bool | Sequence[bool], n: int) -> list[bool]:
    if isinstance(is_query, (bool, np.bool_)):
        return [bool(is_query)] * n
    flags = [bool(f) for f in is_query]
    if len(flags) != n:
        raise ValueError("is_query must be a bool or one flag per text")
    return flags


class _Memo:
    """In-memory (text, is_query) -> vector cache shared by the model-backed encoders."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, bool], np.ndarray] = {}

    def get(self, key: tuple[str, bool]) -> np.ndarray | None:
        return self._cache.get(key)

    def put(self, key: tuple[str, bool], vec: np.ndarray) -> None:
        self._cache[key] = vec

    def __len__(self) -> int:
        return len(self._cache)


def _gather(
    texts: Sequence[str], flags: list[bool], dim: int, memo: _Memo, encode_batch
) -> np.ndarray:
    """Fill an (n, dim) matrix, embedding only the texts that are not cached yet."""
    out = np.zeros((len(texts), dim), dtype=np.float64)
    todo: dict[tuple[str, bool], list[int]] = {}
    for i, (text, flag) in enumerate(zip(texts, flags)):
        key = (text, flag)
        hit = memo.get(key)
        if hit is not None:
            out[i] = hit
        else:
            todo.setdefault(key, []).append(i)
    keys = [k for k in todo if not k[1]] + [k for k in todo if k[1]]
    for start in range(0, len(keys), 32):
        chunk = keys[start : start + 32]
        vectors = unit_rows(encode_batch([text for text, _ in chunk], chunk[0][1]))
        if vectors.shape[0] != len(chunk):
            raise RuntimeError("encoder returned the wrong number of vectors")
        for key, vec in zip(chunk, vectors):
            memo.put(key, vec)
            for i in todo[key]:
                out[i] = vec
    return out


class HashingEncoder:
    """Deterministic hashed bag of words and character n-grams (sign hashing, sublinear TF).

    It captures lexical overlap only, so it is weaker than a trained encoder; it exists so the
    algorithm, tests and demos run with no model download and no network.
    """

    name = "hashing-1024"

    def __init__(self, dim: int = 1024, ngram: int = 3) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self.dim = dim
        self.ngram = ngram
        self._memo = _Memo()

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float64)
        tokens = [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]
        feats = ["w|" + t for t in tokens]
        for t in tokens:
            if len(t) > self.ngram:
                feats += ["c|" + t[i : i + self.ngram] for i in range(len(t) - self.ngram + 1)]
        for feat, count in Counter(feats).items():
            h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest(), "big")
            v[h % self.dim] += (1.0 if h >> 63 else -1.0) * (1.0 + math.log(count))
        return v

    def embed(self, texts: Sequence[str], *, is_query: bool | Sequence[bool] = False) -> np.ndarray:
        texts = list(texts)
        flags = _flags(is_query, len(texts))
        return _gather(texts, flags, self.dim, self._memo, lambda batch, _: [self._vector(t) for t in batch])


class SentenceTransformerEncoder:
    """A sentence-transformers model run locally; defaults to the paper's encoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_ENCODER,
        *,
        device: str | None = None,
        batch_size: int = 32,
        query_instruction: str | None = None,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.name = model_name
        self._device = device
        self._batch_size = batch_size
        self._query_instruction = query_instruction
        self._normalize = normalize
        self._model = None
        self._dim: int | None = None
        self._memo = _Memo()

    @property
    def dim(self) -> int:
        self._load()
        assert self._dim is not None
        return self._dim

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on extras installed
                raise ImportError(
                    "sentence-transformers is not installed; run `pip install 'mine-guard[local]'`"
                ) from exc
            self._model = SentenceTransformer(self.model_name, device=self._device)
            self._dim = int(self._model.get_sentence_embedding_dimension())
        return self._model

    def _encode(self, texts: list[str], is_query: bool) -> list[np.ndarray]:
        model = self._load()
        if is_query and self._query_instruction:
            texts = [self._query_instruction + t for t in texts]
        arr = model.encode(
            list(texts),
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
        )
        return [np.asarray(row, dtype=np.float64) for row in arr]

    def embed(self, texts: Sequence[str], *, is_query: bool | Sequence[bool] = False) -> np.ndarray:
        texts = list(texts)
        self._load()
        flags = _flags(is_query, len(texts))
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)
        return _gather(texts, flags, self.dim, self._memo, self._encode)


class SIEEncoder:
    """Unit vectors from a Superlinked Inferencing Engine deployment.

    The official ``sie-sdk`` is used when it is installed; otherwise this class speaks the same
    REST contract directly (``POST {base_url}/v1/encode/{model}`` with ``Accept: application/json``).
    The model name is an argument because the catalog differs per deployment: ``BAAI/bge-m3``
    is documented on Serverless, and the self-hosted server also ships ``BAAI/bge-large-en-v1.5``,
    the paper's encoder.
    """

    def __init__(
        self,
        model: str = SIE_DEFAULT_ENCODER,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        use_sdk: bool = True,
        options: dict | None = None,
        instruction: str | None = None,
    ) -> None:
        self.model = model
        self.name = f"sie:{model}"
        self.api_key = api_key if api_key is not None else os.environ.get("SIE_API_KEY")
        base = base_url or os.environ.get("SIE_BASE_URL")
        self.base_url = (base or ("https://api.superlinked.com" if self.api_key else "http://localhost:8080")).rstrip("/")
        self.timeout = timeout
        self.options = dict(options or {})
        self.instruction = instruction
        self._client = None
        self._dim: int | None = None
        self._memo = _Memo()
        if use_sdk:
            try:
                from sie_sdk import SIEClient
            except ImportError:
                SIEClient = None  # type: ignore[assignment]
            if SIEClient is not None:
                self._client = SIEClient(base_url=self.base_url, api_key=self.api_key, timeout_s=timeout)

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._encode(["dimension probe"], False)
        assert self._dim is not None
        return self._dim

    def _encode(self, texts: list[str], is_query: bool) -> list[np.ndarray]:
        options = {**self.options, "is_query": is_query}
        vectors: list[np.ndarray]
        if self._client is not None:
            from sie_sdk.types import Item

            results = self._client.encode(
                self.model,
                [Item(text=t) for t in texts],
                output_types=["dense"],
                instruction=self.instruction,
                options=options,
            )
            if not isinstance(results, list):
                results = [results]
            vectors = [np.asarray(r["dense"], dtype=np.float64) for r in results]
        else:
            import httpx

            headers = {"Accept": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            body = {
                "items": [{"text": t} for t in texts],
                "params": {
                    "output_types": ["dense"],
                    "output_dtype": "float32",
                    "instruction": self.instruction,
                    "options": options,
                },
            }
            with httpx.Client(timeout=self.timeout, headers=headers) as http:
                resp = http.post(f"{self.base_url}/v1/encode/{self.model}", json=body)
                resp.raise_for_status()
                payload = resp.json()
            vectors = [np.asarray(item["dense"]["values"], dtype=np.float64) for item in payload["items"]]
        if vectors:
            self._dim = int(vectors[0].shape[0])
        return vectors

    def embed(self, texts: Sequence[str], *, is_query: bool | Sequence[bool] = False) -> np.ndarray:
        texts = list(texts)
        flags = _flags(is_query, len(texts))
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)
        return _gather(texts, flags, self.dim, self._memo, self._encode)


def make_encoder(spec: str, **kwargs):
    """Build an encoder from a short spec.

    "hashing"                       -> HashingEncoder
    "sie" or "sie://<model>"        -> SIEEncoder
    anything else                   -> SentenceTransformerEncoder with that model name
    """
    spec = spec or DEFAULT_ENCODER
    if spec == "hashing":
        return HashingEncoder(**kwargs)
    if spec == "sie" or spec.startswith("sie://"):
        model = spec[len("sie://") :] if spec.startswith("sie://") else SIE_DEFAULT_ENCODER
        return SIEEncoder(model, **kwargs)
    return SentenceTransformerEncoder(spec, **kwargs)
