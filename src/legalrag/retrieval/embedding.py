"""Embedding interface and implementations for LegalRAG (Milestone 2).

Design principles
-----------------
- ``Embedder`` is the only interface the rest of the system touches.
- ``SentenceTransformerEmbedder`` is the concrete M2 implementation.
- Normalization is *always* the caller's explicit decision (``normalize=`` kwarg).
  It is never silently applied in multiple layers.
- Prompt prefixes (Nomic "search_document:" / "search_query:") are injected
  at encode-time so the same Embedder instance can serve both indexing and
  query paths with different prefixes.
- The model-name registry maps short config names to HuggingFace hub identifiers;
  unknown names are passed through unchanged so any HF model works.
- ``from_config`` is the canonical factory for building from a config dict.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

# ---------------------------------------------------------------------------
# Model-name registry: short config name → HuggingFace hub identifier
# ---------------------------------------------------------------------------

_MODEL_REGISTRY: dict[str, str] = {
    "nomic-embed-text": "nomic-ai/nomic-embed-text-v1.5",
}

# Default task-type prefixes for Nomic Embed Text v1.5 (and compatible models).
# These are written into index metadata so M3 can assert the correct prefix.
NOMIC_DOCUMENT_PREFIX: str = "search_document: "
NOMIC_QUERY_PREFIX: str = "search_query: "


def resolve_hf_name(model_name: str) -> str:
    """Return the HuggingFace hub identifier for *model_name*.

    Falls back to *model_name* itself when not in the registry, allowing any
    HF-compatible model to be used by specifying its full hub path in config.
    """
    return _MODEL_REGISTRY.get(model_name, model_name)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class Embedder(ABC):
    """Abstract embedding interface.

    Implementations must be swappable without changing the indexing or
    retrieval code.  The only contract is ``encode()`` and ``dimension``.
    """

    @abstractmethod
    def encode(
        self,
        texts: list[str],
        *,
        normalize: bool = True,
        prompt_prefix: str = "",
        batch_size: int = 32,
    ) -> np.ndarray:
        """Encode *texts* into dense vectors.

        Args:
            texts:         Input strings.
            normalize:     If ``True``, L2-normalise each vector before
                           returning.  Required for FAISS IndexFlatIP to
                           behave as cosine similarity.  Applied *once* here
                           and nowhere else.
            prompt_prefix: Prepended to every text before encoding.
                           Use ``NOMIC_DOCUMENT_PREFIX`` at index time and
                           ``NOMIC_QUERY_PREFIX`` at query time.
            batch_size:    Number of texts per forward pass sent to the
                           underlying model.  Controls peak RAM.  Sourced
                           from ``retrieval.embedding_batch_size`` in
                           config.yaml; defaults to 32.

        Returns:
            ``np.ndarray`` of shape ``(len(texts), self.dimension)``,
            dtype ``float32``.
        """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Output embedding dimension."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Short config-level model name (e.g. ``"nomic-embed-text"``)."""

    @classmethod
    def from_config(cls, retrieval_cfg: dict) -> "Embedder":
        """Build the default Embedder from the ``retrieval`` config section.

        Args:
            retrieval_cfg: The ``retrieval:`` subsection of ``config.yaml``.

        Returns:
            A concrete ``Embedder`` instance ready to use.
        """
        provider = str(retrieval_cfg.get("embedding_provider", "local")).lower()
        if provider == "openrouter":
            return OpenRouterEmbedder.from_config(retrieval_cfg)
        model_name = retrieval_cfg["embedding_model"]
        return SentenceTransformerEmbedder(model_name)


# ---------------------------------------------------------------------------
# Concrete implementation — sentence-transformers
# ---------------------------------------------------------------------------

class SentenceTransformerEmbedder(Embedder):
    """Embedder backed by ``sentence-transformers``.

    Supports any model in the HuggingFace registry.  Uses the short config
    name ``"nomic-embed-text"`` to load ``nomic-ai/nomic-embed-text-v1.5``
    with ``trust_remote_code=True`` as required.
    """

    def __init__(self, model_name: str) -> None:
        """
        Args:
            model_name: Short config-level name (e.g. ``"nomic-embed-text"``)
                        or a full HuggingFace hub path.
        """
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model_name = model_name
        hf_name = resolve_hf_name(model_name)
        self.model = SentenceTransformer(hf_name, trust_remote_code=True)
        self.model.max_seq_length = 2048

    def encode(
        self,
        texts: list[str],
        *,
        normalize: bool = True,
        prompt_prefix: str = "",
        batch_size: int = 32,
    ) -> np.ndarray:
        """Encode *texts*, optionally prefixing and normalising.

        The prefix is applied here so that the same model instance can be
        used for both document indexing (``NOMIC_DOCUMENT_PREFIX``) and
        query encoding (``NOMIC_QUERY_PREFIX``) in M3.

        Normalisation is applied exactly once at this layer.  FAISS and BM25
        must not re-normalise.

        ``batch_size`` controls how many texts are sent through the transformer
        per forward pass.  Sourced from ``retrieval.embedding_batch_size`` in
        config.yaml.  Smaller values reduce peak RAM at the cost of slightly
        longer wall-clock time.
        """
        if prompt_prefix:
            texts = [prompt_prefix + t for t in texts]
        embeddings: np.ndarray = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            batch_size=batch_size,
        )
        return embeddings.astype(np.float32)

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    @property
    def model_name(self) -> str:
        return self._model_name


# ---------------------------------------------------------------------------
# Concrete implementation — OpenRouter embeddings API (free, no local model)
# ---------------------------------------------------------------------------

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_EMBED_PRIMARY = "nvidia/nemotron-3.5-embed-8b:free"
DEFAULT_EMBED_FALLBACK = "nvidia/nemotron-3.5-embed-1b:free"
DEFAULT_EMBED_DIM = 512


class DailyQuotaExhausted(RuntimeError):
    """Raised when the OpenRouter account's free daily quota is spent.

    This is account-level and non-transient: retrying or trying the fallback
    model cannot help, so callers should degrade instead of hammering the API.
    """


def embedding_identity(model: str, dimensions: int, normalize: bool,
                       document_prefix: str = "", preprocessing: str = "none") -> dict:
    """The exact contract a dense index was built with.

    Index compatibility is decided on the whole identity, not dimension alone:
    an 8B index must never be searched with 1B vectors even if both are 512-d.
    """
    return {
        "embedding_model": model,
        "embedding_dimension": int(dimensions),
        "embedding_normalize": bool(normalize),
        "embedding_document_prefix": document_prefix or "",
        "embedding_preprocessing": preprocessing or "none",
    }


def index_namespace(category: str, model: str, sac_enabled: bool) -> str:
    """Single source of truth for on-disk index namespaces (build + serve)."""
    import re

    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return f"{category}_{safe_model}_{'sac' if sac_enabled else 'no_sac'}"


class OpenRouterEmbedder(Embedder):
    """Embeddings via OpenRouter's ``/embeddings`` endpoint.

    Design:
    - Calls only **free** models; primary then fallback (queries only).
    - ``dimensions`` is requested explicitly (both Nemotron models support 512).
    - Bounded retries with backoff for transient failures (429 / 5xx / timeouts).
    - Account-level daily-quota exhaustion is detected and never retried/fallen back.
    - LRU cache is **model-specific** (vectors are keyed by the model that produced them).
    - ``allow_fallback=False`` is used while building indexes so a single index can
      never contain vectors from two different models.
    - Never logs or returns the API key.
    """

    def __init__(
        self,
        primary_model: str = DEFAULT_EMBED_PRIMARY,
        fallback_model: str = DEFAULT_EMBED_FALLBACK,
        dimensions: int = DEFAULT_EMBED_DIM,
        api_key: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        batch_size: int = 128,
        cache_size: int = 4096,
        http_client=None,
        allow_fallback: bool = True,
        normalize: bool = True,
        document_prefix: str = "",
        preprocessing: str = "none",
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.dimensions = int(dimensions)
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.batch_size = max(1, int(batch_size))
        self.allow_fallback = bool(allow_fallback)
        self.default_normalize = bool(normalize)
        self.document_prefix = document_prefix or ""
        self.preprocessing = preprocessing or "none"
        self.daily_quota_exhausted = False
        self._last_model = primary_model
        if api_key is None:
            # Retrievers are built before the generation client, so load .env
            # here too rather than relying on that later call.
            try:
                from dotenv import load_dotenv

                load_dotenv()
            except Exception:
                pass
        self._api_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
        # Cache is keyed by (producing model, text) so an 8B and a 1B vector for
        # the same text can never be confused.
        self._cache: dict[str, np.ndarray] = {}
        self._cache_order: list[str] = []
        self._cache_size = max(16, int(cache_size))
        self._lock = threading.Lock()
        self._owns_client = http_client is None
        if http_client is None:
            import httpx

            self._client = httpx.Client(timeout=timeout)
        else:
            self._client = http_client

    # -- factory ---------------------------------------------------------
    @classmethod
    def from_config(cls, retrieval_cfg: dict, *, allow_fallback: bool = True) -> "OpenRouterEmbedder":
        return cls(
            primary_model=retrieval_cfg.get("embedding_model", DEFAULT_EMBED_PRIMARY),
            fallback_model=retrieval_cfg.get("embedding_fallback_model", DEFAULT_EMBED_FALLBACK),
            dimensions=int(retrieval_cfg.get("embedding_dimensions", DEFAULT_EMBED_DIM)),
            timeout=float(retrieval_cfg.get("embedding_timeout", 30.0)),
            max_retries=int(retrieval_cfg.get("embedding_max_retries", 3)),
            batch_size=int(retrieval_cfg.get("embedding_batch_size", 128)),
            allow_fallback=allow_fallback,
            normalize=bool(retrieval_cfg.get("embedding_normalize", True)),
            document_prefix=retrieval_cfg.get("embedding_document_prefix", "") or "",
            preprocessing=retrieval_cfg.get("embedding_preprocessing", "none") or "none",
        )

    # -- identity --------------------------------------------------------
    def index_identity(self, model: str | None = None) -> dict:
        """Contract recorded in index metadata and required when loading it."""
        return embedding_identity(
            model or self.primary_model, self.dimensions,
            self.default_normalize, self.document_prefix, self.preprocessing,
        )

    # -- properties ------------------------------------------------------
    @property
    def dimension(self) -> int:
        return self.dimensions

    @property
    def model_name(self) -> str:
        return self.primary_model

    # -- cache -----------------------------------------------------------
    def _cache_key(self, model: str, text: str) -> str:
        return hashlib.sha1(f"{model}\x00{text}".encode("utf-8")).hexdigest()

    def _cache_get(self, key: str):
        with self._lock:
            return self._cache.get(key)

    def _cache_put(self, key: str, vector: np.ndarray) -> None:
        with self._lock:
            if key in self._cache:
                return
            self._cache[key] = vector
            self._cache_order.append(key)
            while len(self._cache_order) > self._cache_size:
                oldest = self._cache_order.pop(0)
                self._cache.pop(oldest, None)

    # -- HTTP ------------------------------------------------------------
    @staticmethod
    def _is_daily_quota(response) -> bool:
        """Account-level free daily quota (not a per-model transient limit)."""
        try:
            if response.status_code != 429:
                return False
            text = json.dumps(response.json()).lower()
        except Exception:
            text = (getattr(response, "text", "") or "").lower()
        needles = ("free-models-per-day", "per-day", "daily", "add 10 credits")
        return any(n in text for n in needles)

    def _request(self, model: str, texts: list[str]) -> np.ndarray:
        if self.daily_quota_exhausted:
            raise DailyQuotaExhausted(
                "OpenRouter free daily quota is exhausted; not retrying."
            )
        payload = {"model": model, "input": texts, "dimensions": self.dimensions}
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.post(
                    OPENROUTER_EMBEDDINGS_URL, headers=headers, json=payload
                )
                if response.status_code == 200:
                    data = response.json().get("data") or []
                    vectors = [item["embedding"] for item in data]
                    if len(vectors) != len(texts):
                        raise ValueError("embedding count mismatch")
                    self._last_model = model
                    return np.asarray(vectors, dtype=np.float32)
                if response.status_code in (401, 403):
                    raise PermissionError("embedding auth failed")
                if self._is_daily_quota(response):
                    # Account-wide and non-transient: fail immediately.
                    self.daily_quota_exhausted = True
                    raise DailyQuotaExhausted(
                        "OpenRouter free daily quota is exhausted; not retrying."
                    )
                # Per-model 429 / 5xx / other -> retryable
                last_error = RuntimeError(f"HTTP {response.status_code}")
            except (PermissionError, DailyQuotaExhausted):
                raise
            except Exception as exc:  # network/timeout/parse
                last_error = exc
            time.sleep(min(2 ** attempt * 0.5, 4.0))
        raise RuntimeError(f"embedding request failed for {model}: {last_error}")

    # -- encode ----------------------------------------------------------
    def encode(
        self,
        texts: list[str],
        *,
        normalize: bool = True,
        prompt_prefix: str = "",
        batch_size: int = 0,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float32)
        if not self._api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set; cannot embed via OpenRouter.")

        prepared = [prompt_prefix + t for t in texts]
        result = np.zeros((len(prepared), self.dimensions), dtype=np.float32)
        pending: list[tuple[int, str, str]] = []

        # Vectors are cached per producing model; infer which model served a
        # cached vector so a fallback-produced vector is never mistaken for the
        # primary model's.
        cache_models = [self.primary_model]
        if self.allow_fallback and self.fallback_model and self.fallback_model != self.primary_model:
            cache_models.append(self.fallback_model)

        for i, text in enumerate(prepared):
            for model in cache_models:
                cached = self._cache_get(self._cache_key(model, text))
                if cached is not None:
                    result[i] = cached
                    break
            else:
                pending.append((i, "", text))

        if pending:
            size = batch_size or self.batch_size
            for start in range(0, len(pending), size):
                chunk = pending[start:start + size]
                vectors = self._embed_with_fallback([c[2] for c in chunk])
                produced_by = self._last_model or self.primary_model
                for (idx, _key, text), vector in zip(chunk, vectors):
                    result[idx] = vector
                    self._cache_put(self._cache_key(produced_by, text), vector)

        if normalize:
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            result = result / np.clip(norms, 1e-12, None)
        return result.astype(np.float32)

    def _embed_with_fallback(self, texts: list[str]) -> np.ndarray:
        """Embed with the primary model, falling back only when allowed.

        Fallback is disabled during index construction so a single index can
        never mix vectors from two models.
        """
        try:
            return self._request(self.primary_model, texts)
        except (PermissionError, DailyQuotaExhausted):
            # Account-level failures are not per-model; a fallback cannot help.
            raise
        except Exception:
            if (not self.allow_fallback or self.daily_quota_exhausted
                    or not self.fallback_model
                    or self.fallback_model == self.primary_model):
                raise
            return self._request(self.fallback_model, texts)

    def close(self) -> None:
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass
