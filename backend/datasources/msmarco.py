from __future__ import annotations

import pyarrow.parquet as pq
import requests

from backend.config import cfg
from backend.datasources.base import DataSource, Document


class MSMARCODataSource(DataSource):
    """Load ai4bharat/MSMARCO-XI Hindi parquet with PyArrow (fast, low memory).

    Downloads the parquet file to a local temp path, then reads only the
    columns we need with a row limit. Much faster than HuggingFace streaming.

    Creates Documents for BOTH English and Hindi passages.
    """

    PARQUET_URL = (
        "https://huggingface.co/datasets/ai4bharat/MSMARCO-XI"
        "/resolve/main/train/hintrain.parquet"
    )
    LOCAL_CACHE = "./hintrain.parquet"

    def _download_if_needed(self) -> str:
        import os
        if os.path.exists(self.LOCAL_CACHE):
            print(f"[DataSource] Using cached {self.LOCAL_CACHE}")
            return self.LOCAL_CACHE

        print(f"[DataSource] Downloading Hindi parquet from HuggingFace...")
        resp = requests.get(self.PARQUET_URL, stream=True, timeout=300)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(self.LOCAL_CACHE, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total and downloaded % (50 * 1024 * 1024) == 0:
                    print(f"  Downloaded {downloaded / 1024 / 1024:.0f}MB / {total / 1024 / 1024:.0f}MB")
        print(f"[DataSource] Download complete: {self.LOCAL_CACHE}")
        return self.LOCAL_CACHE

    def load(self, max_samples: int | None = None) -> list[Document]:
        limit = max_samples or cfg.DATASET_MAX_SAMPLES

        path = self._download_if_needed()

        # Read parquet with row limit — PyArrow handles this efficiently
        parquet_file = pq.ParquetFile(path)
        # Use batches for memory efficiency
        batches = parquet_file.iter_batches(
            batch_size=1000,
            columns=["query", "Eng_Query", "Answer", "Eng_Answer", "passages"],
        )

        documents: list[Document] = []
        row_idx = 0

        for batch in batches:
            df = batch.to_pandas()
            for _, row in df.iterrows():
                if len(documents) >= limit:
                    return documents

                query_hi = row["query"]
                query_en = row.get("Eng_Query", "")
                answer_hi = row.get("Answer", "")
                answer_en = row.get("Eng_Answer", "")
                passages = row.get("passages", {})

                if not isinstance(passages, dict):
                    continue

                is_selected = passages.get("is_selected", [])
                en_passages = passages.get("English_passages", [])
                hi_passages = passages.get("Translated_passages", [])

                # English passages
                for pidx, ptext in enumerate(en_passages):
                    selected = is_selected[pidx] if pidx < len(is_selected) else 0
                    documents.append(
                        Document(
                            doc_id=f"msmarco_{row_idx}_en_p{pidx}",
                            content=ptext,
                            metadata={
                                "source": "msmarco_xi",
                                "query_id": row_idx,
                                "query": query_en or query_hi,
                                "answer": answer_en or answer_hi,
                                "passage_index": pidx,
                                "is_relevant": selected == 1,
                                "language": "en",
                            },
                        )
                    )

                # Hindi passages
                for pidx, ptext in enumerate(hi_passages):
                    selected = is_selected[pidx] if pidx < len(is_selected) else 0
                    documents.append(
                        Document(
                            doc_id=f"msmarco_{row_idx}_hi_p{pidx}",
                            content=ptext,
                            metadata={
                                "source": "msmarco_xi",
                                "query_id": row_idx,
                                "query": query_hi,
                                "answer": answer_hi,
                                "passage_index": pidx,
                                "is_relevant": selected == 1,
                                "language": "hi",
                            },
                        )
                    )

                row_idx += 1

        return documents
