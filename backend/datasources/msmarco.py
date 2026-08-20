from __future__ import annotations

from datasets import load_dataset

from backend.config import cfg
from backend.datasources.base import DataSource, Document


class MSMARCODataSource(DataSource):
    """Load the ai4bharat/MSMARCO-XI Hindi subset from Hugging Face.

    Each dataset row has: query, answers, passages, source_lang, target_lang.
    We flatten each query + its passages into Documents, preserving the
    query-passage relationship via metadata.
    """

    def load(self, max_samples: int | None = None) -> list[Document]:
        limit = max_samples or cfg.DATASET_MAX_SAMPLES

        ds = load_dataset(
            cfg.DATASET_NAME,
            cfg.DATASET_SUBSET,
            split=cfg.DATASET_SPLIT,
            streaming=True,
        )

        documents: list[Document] = []
        for idx, row in enumerate(ds):
            if idx >= limit:
                break

            query = row["query"]
            answers = row["answers"]
            passages = row["passages"]

            # passages is a dict with 'passage_text' (list[str]) and 'is_selected' (list[int])
            passage_texts = passages.get("passage_text", [])
            is_selected = passages.get("is_selected", [])

            for pidx, ptext in enumerate(passage_texts):
                selected = is_selected[pidx] if pidx < len(is_selected) else 0
                doc_id = f"msmarco_{idx}_p{pidx}"
                documents.append(
                    Document(
                        doc_id=doc_id,
                        content=ptext,
                        metadata={
                            "source": "msmarco_xi",
                            "query_id": idx,
                            "query": query,
                            "answers": answers,
                            "passage_index": pidx,
                            "is_relevant": selected == 1,
                            "language": cfg.DATASET_SUBSET,
                        },
                    )
                )

        return documents
