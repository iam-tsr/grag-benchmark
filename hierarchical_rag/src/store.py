"""Persist separate FAISS indexes for page summaries and their detailed chunks."""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate, batched
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
from numpy.typing import NDArray

from langchain_core.embeddings import Embeddings


@dataclass(frozen=True)
class Page:
    source: str
    number: int
    chunks: list[str]



def _build_index(texts: Iterable[str], embeddings: Embeddings) -> faiss.IndexHNSWFlat:
    index = None
    for batch in batched(texts, 64):
        vectors = np.asarray(embeddings.embed_documents(list(batch)), dtype=np.float32)
        if index is None:
            index = faiss.IndexHNSWFlat(vectors.shape[1], 32)
        index.add(vectors)
    if index is None:
        raise ValueError("Cannot build an empty vector index")
    return index


class HierarchicalStore:
    def __init__(
        self,
        pages: list[Page],
        summaries: faiss.Index,
        details: faiss.Index,
        embedding_model: str,
    ) -> None:
        self.pages = pages
        self.summaries = summaries
        self.details = details
        self.embedding_model = embedding_model
        self.offsets = list(accumulate((len(page.chunks) for page in pages), initial=0))
        if (
            summaries.ntotal != len(pages)
            or details.ntotal != self.offsets[-1]
            or summaries.d != details.d
        ):
            raise ValueError("Summary index, chunk index, and page metadata do not match")

    @classmethod
    def build(
        cls, pages: list[Page], summaries: list[str], embeddings: Embeddings
    ) -> "HierarchicalStore":
        return cls(
            pages,
            _build_index(summaries, embeddings),
            _build_index((chunk for page in pages for chunk in page.chunks), embeddings),
            embeddings.model,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Index already exists: {path}")
        with TemporaryDirectory(dir=path.parent) as temp:
            staging = Path(temp) / "index"
            staging.mkdir()
            faiss.write_index(self.summaries, str(staging / "summaries.faiss"))
            faiss.write_index(self.details, str(staging / "chunks.faiss"))
            with (staging / "pages.json").open("w", encoding="utf-8") as file:
                json.dump(
                    {"embedding_model": self.embedding_model, "pages": [vars(page) for page in self.pages]},
                    file,
                    ensure_ascii=False,
                )
            staging.rename(path)

    @classmethod
    def load(cls, path: Path) -> "HierarchicalStore":
        with (path / "pages.json").open(encoding="utf-8") as file:
            metadata = json.load(file)
        return cls(
            [Page(**page) for page in metadata["pages"]],
            faiss.read_index(str(path / "summaries.faiss")),
            faiss.read_index(str(path / "chunks.faiss")),
            metadata["embedding_model"],
        )

    def top_pages(self, query: NDArray[np.float32], k: int) -> list[int]:
        _, ids = self.summaries.search(query, min(k, len(self.pages)))
        return [int(page_id) for page_id in ids[0] if page_id >= 0]

    def top_chunks(self, query: NDArray[np.float32], page_id: int, k: int) -> list[str]:
        start, stop = self.offsets[page_id : page_id + 2]
        params = faiss.SearchParameters(sel=faiss.IDSelectorRange(start, stop))
        _, ids = self.details.search(query, min(k, stop - start), params=params)
        chunks = self.pages[page_id].chunks
        return [chunks[int(chunk_id) - start] for chunk_id in ids[0] if chunk_id >= 0]
