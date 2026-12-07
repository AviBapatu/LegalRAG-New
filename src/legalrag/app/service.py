"""Chat orchestration: retrieval -> grounded answer -> API response (M7).

Reuses ``legalrag.generation.service.LegalAnswerService`` for retrieval,
prompting, OpenRouter generation, and citation-label validation, then adds
related cases and explicit limitations for the API response.
"""

from __future__ import annotations

from typing import Any
import logging

logger = logging.getLogger(__name__)

from legalrag.generation.service import LegalAnswerService

EVIDENCE_EXCERPT_CHARS = 1500
MAX_RETRIEVAL_QUERY_CHARS = 500

SUPPORT_LIMITATION = (
    "Citation labels were checked against the supplied passages; substantive "
    "legal support for each claim has not been verified."
)
ADVICE_LIMITATION = (
    "This response is general legal information, not legal advice or a guarantee "
    "of any outcome. Consult a qualified lawyer for your situation."
)
NO_EVIDENCE_LIMITATION = (
    "No supporting passages were retrieved from the indexed corpus, so the "
    "answer is not evidence-grounded."
)
RETRIEVED_NO_TEXT_LIMITATION = (
    "Passages were retrieved but their full text could not be loaded, so no "
    "grounded answer was produced."
)


def _first(record: dict, *keys: str) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, "", []):
            return value
    return None


def _metadata_text(record: dict, *keys: str) -> str | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _merge(base: dict, overlay: dict) -> dict:
    merged = dict(base or {})
    for key, value in (overlay or {}).items():
        if merged.get(key) in (None, "", []):
            merged[key] = value
    return merged


def _excerpt(record: dict, limit: int) -> str:
    text = str(record.get("original_text") or record.get("text") or "").strip()
    if len(text) > limit:
        return text[:limit] + "…"
    return text


class ChatService:
    """Produce a grounded, citation-annotated chat response."""

    def __init__(
        self,
        retriever: Any,
        text_store: Any,
        client: Any,
        related_k: int = 5,
        excerpt_chars: int = EVIDENCE_EXCERPT_CHARS,
    ) -> None:
        self.retriever = retriever
        self.text_store = text_store
        self.answer_service = LegalAnswerService(retriever, text_store, client)
        self.related_k = related_k
        self.excerpt_chars = excerpt_chars

    def chat(
        self,
        question: str,
        conversation_history: list[dict[str, str]] | None = None,
        allow_retrieval_only: bool = False,
        case_context: str = "",
    ) -> dict[str, Any]:
        retrieval_query = self._retrieval_query(question, conversation_history)
        if case_context:
            retrieval_query = f"{retrieval_query[:500]} {case_context[:1500]}"
        result = self.answer_service.answer(
            question, conversation_history, retrieval_query=retrieval_query,
            allow_retrieval_only=allow_retrieval_only, case_context=case_context
        )

        evidence = [self._evidence_item(item) for item in result["evidence"]]
        try:
            related = self._related_cases(retrieval_query)
            related_unavailable = False
        except Exception as exc:
            logger.warning("Related-case retrieval failed: %s", type(exc).__name__)
            related = []
            related_unavailable = True
        limitations = self._limitations(result, evidence)
        if getattr(self.retriever, "last_retrieval_mode", None) == "bm25_only":
            limitations.append("Keyword-only retrieval: semantic embedding search was not used for this response.")
        if related_unavailable:
            limitations.append("Related-case retrieval was unavailable; retry to explore judgments.")

        return {
            "question": question,
            "answer": result["answer"],
            "generation_status": result.get("generation_status", "complete" if evidence else "no_evidence"),
            "evidence": evidence,
            "related_cases": related,
            "limitations": limitations,
            "citation_validation": result["citation_validation"],
            "retrieved_count": result["retrieved_count"],
            "used_count": result["used_count"],
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _retrieval_query(question: str, conversation_history: list[dict[str, str]] | None) -> str:
        """Blend the latest prior *user* question into the retrieval query.

        Follow-ups such as "explain that provision" lack the referent when used
        alone. Retrieval still runs fresh for every turn; prior assistant
        answers are never treated as evidence.
        """
        if not conversation_history:
            return question
        prior_user = [
            str(turn.get("content", "")).strip()
            for turn in conversation_history
            if turn.get("role") == "user" and turn.get("content")
        ]
        if not prior_user:
            return question
        # A self-contained new legal topic should not inherit an unrelated one.
        import re
        explicit = re.search(r"\b(?:article|section)\s+\d+[a-z]?\b", question, re.I)
        if explicit:
            return question
        # Preserve the original topic through chains of short follow-ups.
        previous = prior_user[-3:]
        anchor = next((q for q in reversed(previous) if re.search(r"\b(?:article|section)\s+\d+[a-z]?\b", q, re.I)), previous[0])
        combined = f"{anchor[:200]} {prior_user[-1][:120]} {question[:180]}" if anchor != prior_user[-1] else f"{anchor[:300]} {question[:200]}"
        return combined.strip()[:MAX_RETRIEVAL_QUERY_CHARS]

    def _related_cases(self, question: str) -> list[dict[str, Any]]:
        related_fn = getattr(self.retriever, "related_cases", None)
        if related_fn is None:
            return []
        raw = related_fn(question, self.related_k)
        ids = [chunk_id for chunk_id, _, _ in raw]
        texts = self.text_store.get_many(ids) if ids else {}

        cases: list[dict[str, Any]] = []
        seen: set[str] = set()
        for chunk_id, score, meta in raw:
            combined = _merge(meta, texts.get(chunk_id) or {})
            text = _excerpt(combined, self.excerpt_chars)
            doc = str(combined.get("source_doc") or chunk_id.rsplit("/", 1)[0])
            if not text or doc in seen:
                continue
            seen.add(doc)
            cases.append({
                "chunk_id": chunk_id,
                "source_doc": _first(combined, "source_doc"),
                "section": _first(combined, "section"),
                "heading": _first(combined, "heading"),
                "case_name": _metadata_text(combined, "case_name", "case_title", "title"),
                "citation": _metadata_text(combined, "citation", "neutral_citation"),
                "court": _first(combined, "court"),
                "date": _first(combined, "date"),
                "retrieval_score": float(score),
                "text": text,
            })
        return cases

    def _evidence_item(self, record: dict) -> dict[str, Any]:
        return {
            "chunk_id": record.get("chunk_id"),
            "category": _first(record, "category"),
            "source_doc": _first(record, "source_doc"),
            "section": _first(record, "section"),
            "heading": _first(record, "heading"),
            "case_name": _metadata_text(record, "case_name", "case_title"),
            "citation": _metadata_text(record, "citation", "neutral_citation"),
            "parent": _first(record, "parent"),
            "hierarchy_path": record.get("hierarchy_path") or [],
            "court": _first(record, "court"),
            "date": _first(record, "date"),
            "retrieval_score": record.get("retrieval_score"),
            "text": _excerpt(record, self.excerpt_chars),
        }

    def _limitations(self, result: dict, evidence: list[dict]) -> list[str]:
        limitations: list[str] = []

        if not evidence:
            if result.get("retrieved_count", 0) == 0:
                limitations.append(NO_EVIDENCE_LIMITATION)
            else:
                limitations.append(RETRIEVED_NO_TEXT_LIMITATION)

        for warning in result.get("citation_validation", {}).get("warnings", []):
            if "substantive" in warning.lower() and "support" in warning.lower():
                warning = SUPPORT_LIMITATION
            if warning not in limitations:
                limitations.append(warning)

        if result.get("generation_status") != "retrieval_only" and not any("substantive" in item.lower() and "support" in item.lower() for item in limitations):
            limitations.append(SUPPORT_LIMITATION)

        if result.get("generation_status") == "retrieval_only":
            limitations.append("Search results only; no generated legal analysis is available.")
        limitations.append(ADVICE_LIMITATION)
        return limitations
