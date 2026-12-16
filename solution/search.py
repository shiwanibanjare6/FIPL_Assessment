"""Local BM25 and embedding retrieval with reciprocal-rank fusion."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,4}(?:-[A-Z]{2,6})?-\d{3}\b", re.IGNORECASE)
RRF_K = 60


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.casefold())


def _embedder(model_name: str):
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise RuntimeError("fastembed is required; install requirements.txt to build the local embedding index") from exc
    return TextEmbedding(model_name=model_name)


def build_index(tickets_path: str | Path, index_dir: str | Path = "index", model_name: str = "BAAI/bge-small-en-v1.5") -> None:
    from .kb import load_documents

    docs, _ = load_documents(tickets_path)
    embedder = _embedder(model_name)
    vectors = np.asarray(list(embedder.embed([d["search_text"] for d in docs])), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(docs):
        raise RuntimeError("Embedding model returned an unexpected vector shape")
    folder = Path(index_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.save(folder / "embeddings.npy", vectors, allow_pickle=False)


class HybridSearch:
    """Search a previously built index; embedding model and matrices load once."""

    def __init__(self, index_dir: str | Path = "index", model_name: str = "BAAI/bge-small-en-v1.5"):
        folder = Path(index_dir)
        docs_path, vectors_path = folder / "docs.json", folder / "embeddings.npy"
        if not docs_path.is_file() or not vectors_path.is_file():
            raise FileNotFoundError(f"Search index is missing ({folder}); run: python -m solution index --tickets data/tickets/past_tickets.json")
        self.docs: list[dict[str, Any]] = json.loads(docs_path.read_text(encoding="utf-8"))
        self.vectors = np.load(vectors_path, allow_pickle=False)
        if len(self.docs) != len(self.vectors):
            raise ValueError("Search index documents and embeddings have different lengths")
        self.embedder = _embedder(model_name)
        self.bm25 = BM25Okapi([_tokens(d["search_text"]) for d in self.docs])
        self._code_to_docs: dict[str, list[int]] = {}
        for idx, doc in enumerate(self.docs):
            for code in doc.get("error_codes", []):
                self._code_to_docs.setdefault(code.casefold(), []).append(idx)

    def _rank(self, query: str, kind: str) -> list[tuple[int, float]]:
        indexes = [i for i, d in enumerate(self.docs) if d["kind"] == kind]
        if not indexes:
            return []
        scores = np.asarray(self.bm25.get_scores(_tokens(query)))
        bm_order = sorted(indexes, key=lambda i: (-scores[i], self.docs[i]["doc_id"]))
        vector = np.asarray(list(self.embedder.embed([query])), dtype=np.float32)[0]
        norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(vector)
        cosine = np.divide(self.vectors @ vector, norms, out=np.zeros(len(self.docs)), where=norms != 0)
        emb_order = sorted(indexes, key=lambda i: (-float(cosine[i]), self.docs[i]["doc_id"]))
        fused: dict[int, float] = {}
        for order in (bm_order, emb_order):
            for rank, idx in enumerate(order, 1):
                fused[idx] = fused.get(idx, 0.0) + 1 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda item: (-item[1], self.docs[item[0]]["doc_id"]))

    def search(self, query: str, *, ticket_limit: int = 5, note_limit: int = 3,
               code_text: str = "") -> list[dict[str, Any]]:
        ranked_tickets = self._rank(query, "ticket")
        ranked_notes = self._rank(query, "note")
        selected = ranked_tickets[:ticket_limit] + ranked_notes[:note_limit]
        selected_ids = {idx for idx, _ in selected}
        for code in set(m.group(0).casefold() for m in ERROR_CODE_RE.finditer(code_text)):
            selected_ids.update(self._code_to_docs.get(code, []))
        score_map = dict(selected)
        all_ranked = ranked_tickets + ranked_notes
        rank_sim = {idx: max(0.0, min(1.0, float(score) / (2 / (RRF_K + 1)))) for idx, score in all_ranked}
        grouped: dict[str, list[int]] = {}
        for idx in selected_ids:
            grouped.setdefault(self.docs[idx]["source_id"], []).append(idx)

        results: list[dict[str, Any]] = []
        for source_id, indexes in grouped.items():
            indexes.sort(key=lambda i: (-score_map.get(i, 0.0), self.docs[i]["doc_id"]))
            rows = [self.docs[i] for i in indexes]
            best = rows[0]
            result = dict(best)
            result["doc_id"] = source_id
            result["chunk_doc_ids"] = [row["doc_id"] for row in rows]
            result["search_text"] = "\n\n".join(row["search_text"] for row in rows)
            result["public_text"] = "\n\n".join(row["public_text"] for row in rows)
            result["error_codes"] = list(dict.fromkeys(code for row in rows for code in row.get("error_codes", [])))
            result["similarity"] = max((rank_sim.get(i, 0.0) for i in indexes), default=0.0)
            results.append(result)
        return sorted(results, key=lambda row: (-max((score_map.get(i, 0.0)
                                                      for i in grouped[row["source_id"]]), default=0.0),
                                                   row["source_id"]))
