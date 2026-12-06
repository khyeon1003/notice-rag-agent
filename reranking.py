import logging
from typing import Any

from langchain_community.document_compressors import JinaRerank
from langchain_core.documents import Document

from app.core.config import settings
from app.service.agent.schema.reference import Reference
from app.service.agent.schema.state import GraphState

logger = logging.getLogger(__name__)

RERANKER_MODEL = "jina-reranker-v2-base-multilingual"
RERANK_TOP_N = 7
RERANK_SCORE_THRESHOLD = 0.3


async def reranking_node(state: GraphState) -> dict[str, Any]:
    references: list[Reference] = state.get("references") or []
    query: str = state.get("rewritten_query") or state.get("user_query", "")

    if not references:
        return {}

    reranker = JinaRerank(
        jina_api_key=settings.JINA_API_KEY,
        model=RERANKER_MODEL,
        top_n=min(RERANK_TOP_N, len(references)),
    )

    docs = [Document(page_content=ref.content, metadata={"idx": i}) for i, ref in enumerate(references)]

    try:
        reranked = await reranker.acompress_documents(docs, query=query)
        reranked_refs = []
        for doc in reranked:
            idx = doc.metadata.get("idx")
            if not isinstance(idx, int) or not (0 <= idx < len(references)):
                continue
            jina_score = float(doc.metadata.get("relevance_score") or 0.0)
            if jina_score >= RERANK_SCORE_THRESHOLD:
                ref = references[idx]
                reranked_refs.append(ref.model_copy(update={"score": jina_score}))
        return {"references": reranked_refs}
    except Exception:
        logger.exception("reranking failed; fallback to original references")
        return {"references": references}
