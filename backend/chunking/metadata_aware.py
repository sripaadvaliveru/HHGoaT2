from __future__ import annotations

from backend.chunking.base import Chunker
from backend.config import cfg
from backend.datasources.base import Chunk, Document


class MetadataAwareChunker(Chunker):
    """Strategy C: Metadata-aware chunking that preserves query-passage grouping.

    The MSMARCO dataset already groups passages by query. This strategy:
    1. Groups documents by their query_id (from metadata).
    2. Within each group, keeps each passage as a separate chunk (they're
       already meaningful units).
    3. Enriches each chunk with the parent query and relevance label,
       making retrieval query-aware from the start.
    4. If a single passage exceeds max size, it splits it but annotates
       each sub-chunk with the parent passage index.
    """

    strategy_name = "metadata_aware"
    MAX_CHUNK_CHARS = cfg.SEMANTIC_MAX_CHUNK_TOKENS * 4

    def chunk(self, documents: list[Document]) -> list[Chunk]:
        # Group by query_id
        groups: dict[int, list[Document]] = {}
        for doc in documents:
            qid = doc.metadata.get("query_id", -1)
            groups.setdefault(qid, []).append(doc)

        chunks: list[Chunk] = []

        for qid, group in groups.items():
            query_text = group[0].metadata.get("query", "") if group else ""

            for doc in group:
                text = doc.content.strip()
                if not text:
                    continue

                # If passage fits in one chunk, keep it whole
                if len(text) <= self.MAX_CHUNK_CHARS:
                    chunks.append(
                        Chunk(
                            chunk_id=self._make_chunk_id(doc.doc_id, 0, self.strategy_name),
                            doc_id=doc.doc_id,
                            content=text,
                            strategy=self.strategy_name,
                            metadata={
                                **doc.metadata,
                                "chunk_index": 0,
                                "parent_query": query_text,
                                "group_size": len(group),
                                "strategy_note": "passage_whole",
                            },
                        )
                    )
                else:
                    # Split oversized passage, preserving metadata
                    import re
                    sentences = re.split(r'(?<=[।.])\s*', text)
                    sentences = [s.strip() for s in sentences if s.strip()]

                    current = ""
                    sub_idx = 0
                    for sent in sentences:
                        if len(current) + len(sent) > self.MAX_CHUNK_CHARS and current:
                            chunks.append(
                                Chunk(
                                    chunk_id=self._make_chunk_id(doc.doc_id, sub_idx, self.strategy_name),
                                    doc_id=doc.doc_id,
                                    content=current.strip(),
                                    strategy=self.strategy_name,
                                    metadata={
                                        **doc.metadata,
                                        "chunk_index": sub_idx,
                                        "parent_query": query_text,
                                        "group_size": len(group),
                                        "strategy_note": "passage_split",
                                    },
                                )
                            )
                            sub_idx += 1
                            current = sent
                        else:
                            current += " " + sent

                    if current.strip():
                        chunks.append(
                            Chunk(
                                chunk_id=self._make_chunk_id(doc.doc_id, sub_idx, self.strategy_name),
                                doc_id=doc.doc_id,
                                content=current.strip(),
                                strategy=self.strategy_name,
                                metadata={
                                    **doc.metadata,
                                    "chunk_index": sub_idx,
                                    "parent_query": query_text,
                                    "group_size": len(group),
                                    "strategy_note": "passage_split",
                                },
                            )
                        )

        return chunks
