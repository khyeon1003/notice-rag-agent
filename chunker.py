import re
from collections.abc import Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.service.ingest.embedding.config.chunker_config import ChunkingConfig
from app.service.ingest.embedding.tokenization.tokenizers import OpenAITokenCounter
from app.service.ingest.embedding.types.chunk import Chunk


class Chunker:
    # 숫자/항목 시작 패턴들: "1. ", "2) ", "① ", "⑩ ", "Ⅰ.", "iv)" 등
    _NUM_BULLET = r"(?:\d{1,3}[\.\)]|[①-⑳]|[Ⅰ-Ⅹ]|[ivx]{1,5}[\.\)])"
    _ITEM_SPLITTER = re.compile(rf"\n(?=\s*{_NUM_BULLET}\s+)")

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()
        self.counter = OpenAITokenCounter(settings.OPENAI_EMBEDDING_MODEL)

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.max_tokens,
            chunk_overlap=self.config.overlap_tokens,
            separators=["\n\n", "\n", " ", ""],
            length_function=self.counter.count,
        )

        self.enable_item_split: bool = getattr(self.config, "enable_item_split", True)
        self.normalize_newlines: bool = getattr(self.config, "normalize_newlines", True)

    ##제목 붙여서 청크 만들기
    def chunk_text_with_title(self, title: str, body: str) -> list[Chunk]:
        title = (title or "").strip()
        body = (body or "").strip()
        if not body:
            return []
        chunks = self.chunk_text(body)

        if not title:
            return chunks

        prefix = f"제목: {title}\n\n"
        prefix_tokens = self.counter.count(prefix)
        max_t = int(self.config.max_tokens)
        out: list[Chunk] = []
        for i, c in enumerate(chunks):
            budget = max_t - prefix_tokens
            if budget <= 0:
                doc = f"제목: {title}"
            else:
                doc_body = c.document
                # 본문 토큰이 budget 넘으면 splitter로 다시 줄여서 첫 조각만 사용
                if self.counter.count(doc_body) > budget:
                    tmp_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=budget,
                        chunk_overlap=0,
                        separators=["\n\n", "\n", " ", ""],
                        length_function=self.counter.count,
                    )
                    pieces = [x.strip() for x in tmp_splitter.split_text(doc_body) if x.strip()]
                    doc_body = pieces[0] if pieces else ""
                doc = prefix + doc_body

            out.append(
                Chunk(
                    document=doc,
                    chunk_index=i,
                    token_count=self.counter.count(doc),
                )
            )
        return out

    def chunk_text(self, text: str) -> list[Chunk]:
        cleaned = (text or "").strip()
        if not cleaned:
            return []

        # 0-1) 과대 개행 축소 (문단 구분만 남김)
        if self.normalize_newlines:
            cleaned = self._normalize_newlines(cleaned)

        # 1) "문단 우선"으로 유닛 구성
        units = self._make_units(cleaned)

        # 2) max_tokens 초과 유닛만 splitter로 강제 분할
        units = self._split_oversized_units(units)

        # 2) 짧은 조각 병합
        merged = self._merge_short_units(units)

        return [
            Chunk(
                document=raw,
                chunk_index=idx,
                token_count=self.counter.count(raw),
            )
            for idx, raw in enumerate(merged)
        ]

    def _make_units(self, cleaned: str) -> list[str]:
        # 문단 split: 빈 줄(2개 이상) 기준
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]

        units: list[str] = []
        for p in paragraphs:
            units.extend(self._split_paragraph(p))
        return units

    def _split_paragraph(self, p: str) -> list[str]:
        p = (p or "").strip()
        if not p:
            return []

        if not self.enable_item_split:
            return [p]

        # 문단 내부에 숫자 bullet이 보이면 항목 split 시도
        if re.search(rf"^\s*{self._NUM_BULLET}\s+", p, re.MULTILINE):
            parts = re.split(self._ITEM_SPLITTER, p.strip())
            return [x.strip() for x in parts if x.strip()]

        return [p]

    def _split_oversized_units(self, units: Sequence[str]) -> list[str]:
        """
        max_tokens 초과하는 유닛만 RecursiveCharacterTextSplitter로 분할.
        (token length function이 이미 연결돼 있으니 이게 가장 정확함)
        """
        out: list[str] = []
        max_t = max(1, int(self.config.max_tokens))

        for u in units:
            u = (u or "").strip()
            if not u:
                continue

            if self.counter.count(u) <= max_t:
                out.append(u)
                continue

            # oversized만 splitter로 분할
            pieces = [x.strip() for x in self.splitter.split_text(u) if x.strip()]
            out.extend(pieces)

        return out

    def _merge_short_units(self, units: Sequence[str]) -> list[str]:
        merged: list[str] = []
        buf = ""

        for u in units:
            u = (u or "").strip()
            if not u:
                continue

            if not buf:
                buf = u
                continue

            # buf가 너무 짧으면 합침
            if self.counter.count(buf) < self.config.min_tokens:
                candidate = (buf + "\n\n" + u).strip()

                if self.counter.count(candidate) > self.config.max_tokens:
                    merged.append(buf)
                    buf = u
                else:
                    buf = candidate
            else:
                merged.append(buf)
                buf = u

        if buf:
            merged.append(buf)

        return merged

    @staticmethod
    def _normalize_newlines(s: str) -> str:
        s = re.sub(r"\n{3,}", "\n\n", s)
        return "\n".join(line.rstrip() for line in s.splitlines())
