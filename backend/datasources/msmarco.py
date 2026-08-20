from __future__ import annotations

from datasets import load_dataset

from backend.config import cfg
from backend.datasources.base import DataSource, Document


class MSMARCODataSource(DataSource):
    """Load ai4bharat/MSMARCO-XI Hindi parquet (contains both Hindi + English fields).

    Dataset structure per row:
      - query (Hindi), Eng_Query (English)
      - Answer (Hindi), Eng_Answer (English)
      - passages: { English_passages: list[str], Translated_passages: list[str], is_selected: list[int] }
      - source_lang, target_lang

    Creates Documents for BOTH English and Hindi passages so the system
    can handle queries in either language.
    """

    def load(self, max_samples: int | None = None) -> list[Document]:
        limit = max_samples or cfg.DATASET_MAX_SAMPLES

        hindi_url = (
            f"https://huggingface.co/datasets/{cfg.DATASET_NAME}/resolve/main/train/hintrain.parquet"
        )
        ds = load_dataset("parquet", data_files=hindi_url, split="train", streaming=True)

        documents: list[Document] = []
        for idx, row in enumerate(ds):
            if len(documents) >= limit:
                break

            query_hi = row["query"]
            query_en = row.get("Eng_Query", "")
            answer_hi = row.get("Answer", "")
            answer_en = row.get("Eng_Answer", "")
            passages = row.get("passages", {})
            is_selected = passages.get("is_selected", [])

            en_passages = passages.get("English_passages", [])
            hi_passages = passages.get("Translated_passages", [])

            # Index English passages
            for pidx, ptext in enumerate(en_passages):
                selected = is_selected[pidx] if pidx < len(is_selected) else 0
                documents.append(
                    Document(
                        doc_id=f"msmarco_{idx}_en_p{pidx}",
                        content=ptext,
                        metadata={
                            "source": "msmarco_xi",
                            "query_id": idx,
                            "query": query_en or query_hi,
                            "answer": answer_en or answer_hi,
                            "passage_index": pidx,
                            "is_relevant": selected == 1,
                            "language": "en",
                        },
                    )
                )

            # Index Hindi passages
            for pidx, ptext in enumerate(hi_passages):
                selected = is_selected[pidx] if pidx < len(is_selected) else 0
                documents.append(
                    Document(
                        doc_id=f"msmarco_{idx}_hi_p{pidx}",
                        content=ptext,
                        metadata={
                            "source": "msmarco_xi",
                            "query_id": idx,
                            "query": query_hi,
                            "answer": answer_hi,
                            "passage_index": pidx,
                            "is_relevant": selected == 1,
                            "language": "hi",
                        },
                    )
                )

        return documents
