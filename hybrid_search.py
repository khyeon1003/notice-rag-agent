import logging
from datetime import date

import sqlalchemy.exc
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.infrastructure.ai import get_embeddings
from app.service.agent.schema.reference import Reference

logger = logging.getLogger(__name__)

# pg_trgm 기반 trigram 유사도 검색 (한국어 부분 문자열 매칭)
# word_similarity: 짧은 쿼리가 긴 문서 안에 포함되는 정도를 측정
_HYBRID_SQL = text("""
WITH dense AS (
    SELECT id,
           ROW_NUMBER() OVER (ORDER BY embedding <=> CAST(:vec AS vector)) AS rank
    FROM announcement_embedding
    WHERE (CAST(:written_after AS date) IS NULL OR written_at >= CAST(:written_after AS date))
    ORDER BY embedding <=> CAST(:vec AS vector)
    LIMIT :k
),
trgm AS (
    SELECT id,
           ROW_NUMBER() OVER (
               ORDER BY word_similarity(:query, document) DESC
           ) AS rank
    FROM announcement_embedding
    WHERE :query <<% document
      AND (CAST(:written_after AS date) IS NULL OR written_at >= CAST(:written_after AS date))
    LIMIT :k
),
rrf AS (
    SELECT
        COALESCE(d.id, t.id) AS id,
        COALESCE(1.0 / (60 + d.rank), 0) + COALESCE(1.0 / (60 + t.rank), 0) AS score
    FROM dense d
    FULL OUTER JOIN trgm t ON d.id = t.id
)
SELECT
    ae.document,
    ae.chunk_index,
    ae.announcement_id,
    ae.title,
    ae.url,
    r.score
FROM rrf r
JOIN announcement_embedding ae ON ae.id = r.id
ORDER BY r.score DESC
LIMIT :k
""")

_DENSE_ONLY_SQL = text("""
SELECT
    ae.document,
    ae.chunk_index,
    ae.announcement_id,
    ae.title,
    ae.url,
    1.0 / (60 + ROW_NUMBER() OVER (ORDER BY ae.embedding <=> CAST(:vec AS vector))) AS score
FROM announcement_embedding ae
WHERE (CAST(:written_after AS date) IS NULL OR written_at >= CAST(:written_after AS date))
ORDER BY ae.embedding <=> CAST(:vec AS vector)
LIMIT :k
""")


async def hybrid_search(
    engine: AsyncEngine,
    query: str,
    k: int = 15,
    written_after: date | None = date(2000, 1, 1),
) -> list[Reference]:
    embeddings = get_embeddings()
    vec = await embeddings.aembed_query(query)
    vec_str = "[" + ",".join(str(v) for v in vec) + "]"
    async with engine.connect() as conn:
        try:
            result = await conn.execute(
                _HYBRID_SQL,
                {"vec": vec_str, "query": query, "k": k, "written_after": written_after},
            )
        except sqlalchemy.exc.DBAPIError as e:
            logger.warning("hybrid_search fallback to dense-only: %s", e, exc_info=True)
            result = await conn.execute(
                _DENSE_ONLY_SQL,
                {"vec": vec_str, "k": k, "written_after": written_after},
            )
        rows = result.fetchall()

    return [
        Reference(
            announcement_id=row.announcement_id,
            chunk_index=row.chunk_index,
            title=row.title,
            content=row.document,
            url=row.url,
            score=float(row.score),
        )
        for row in rows
    ]
