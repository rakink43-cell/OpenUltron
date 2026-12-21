"""Tests for the DenseMemory backend.

Retrieval-quality tests run against a tiny deterministic bag-of-words
embedder instead of a live Ollama daemon: the corpus is small, and a
transparent lexical embedder keeps the tests hermetic while still
exercising the chunker, dedupe, normalisation, and top-k ranking paths.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

import pytest

from ultron.tools.storage.dense import (
    DenseMemory,
    MdChunk,
    chunk_markdown,
    dedupe_chunks,
)
from ultron.tools.storage.embeddings import Embedder

_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "docs"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i in is it
    me my of on or that the this to was what when where which who why with
    you your""".split()
)


class HashingEmbedder(Embedder):
    """Deterministic lexical embedder: hashed bag-of-words, L2-normalised.

    Produces a fixed-width vector per text by hashing each token into a
    bucket and counting it, then normalising to unit length so cosine
    similarity is a plain dot product. Overlapping vocabulary ⇒ high
    similarity; disjoint vocabulary ⇒ near zero. No network, no model.
    """

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim
        self.calls = 0

    def embed(self, texts):  # type: ignore[override]
        import numpy as np

        self.calls += 1
        out = np.zeros((len(texts), self._dim), dtype=float)
        for row, text in enumerate(texts):
            tokens = [
                tok
                for tok in _TOKEN_RE.findall(str(text).lower())
                if tok not in _STOPWORDS
            ]
            for tok, count in Counter(tokens).items():
                idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self._dim
                out[row, idx] += float(count)
            norm = float(np.linalg.norm(out[row]))
            if norm:
                out[row] /= norm
        return out

    def dim(self) -> int:
        return self._dim


# ---------------------------------------------------------------------------
# Hashing embedder sanity
# ---------------------------------------------------------------------------


class TestHashingEmbedder:
    def test_unit_norm_and_determinism(self) -> None:
        import numpy as np

        emb = HashingEmbedder()
        a = emb.embed(["the quick brown fox"])
        b = emb.embed(["the quick brown fox"])
        assert a.shape == (1, emb.dim())
        assert np.allclose(a, b)
        assert np.isclose(np.linalg.norm(a[0]), 1.0)
        assert np.isclose(np.linalg.norm(emb.embed(["zzz unknown tokens"])[0]), 1.0)


# ---------------------------------------------------------------------------
# Chunking unit tests
# ---------------------------------------------------------------------------


class TestChunkMarkdown:
    def test_empty_text(self):
        assert chunk_markdown("") == []
        assert chunk_markdown("   \n\n  ") == []

    def test_single_section_without_splits(self):
        md = (
            "# Title\n\nSome body paragraph with a few sentences. Enough to be a chunk."
        )
        chunks = chunk_markdown(md, source="t.md")
        assert len(chunks) == 1
        assert chunks[0].breadcrumb == "Title"
        assert "body paragraph" in chunks[0].content

    def test_splits_on_h2_and_h3(self):
        md = (
            "# Book\n\n"
            "## Chapter One\n\nfirst body.\n\n"
            "### Section A\n\nalpha body.\n\n"
            "### Section B\n\nbeta body.\n\n"
            "## Chapter Two\n\ngamma body.\n"
        )
        chunks = chunk_markdown(md, source="t.md")
        breadcrumbs = [c.breadcrumb for c in chunks]
        # Every header change becomes a new chunk
        assert "Book > Chapter One" in breadcrumbs
        assert "Book > Chapter One > Section A" in breadcrumbs
        assert "Book > Chapter One > Section B" in breadcrumbs
        assert "Book > Chapter Two" in breadcrumbs

    def test_ignores_headers_inside_code_fences(self):
        # Inside a fenced code block, lines starting with '#' are
        # shell/python comments, not markdown headers.
        md = (
            "# Guide\n\n"
            "## Install\n\n"
            "Run these commands:\n\n"
            "```bash\n"
            "# Install Homebrew\n"
            "# Build the Rust extension\n"
            "brew install rust\n"
            "```\n\n"
            "Then verify.\n"
        )
        chunks = chunk_markdown(md, source="t.md")
        breadcrumbs = [c.breadcrumb for c in chunks]
        assert "Guide > Install" in breadcrumbs
        # Must NOT have parsed the shell comments as headers:
        assert not any("Install Homebrew" in b for b in breadcrumbs)
        assert not any("Build the Rust extension" in b for b in breadcrumbs)

    def test_oversize_section_is_split_with_overlap(self):
        body = " ".join(["word"] * 2500)
        md = f"# Big\n\n## Section\n\n{body}\n"
        chunks = chunk_markdown(
            md,
            source="t.md",
            max_section_tokens=500,
            paragraph_overlap_tokens=50,
        )
        assert len(chunks) >= 2
        for c in chunks:
            # Every chunk carries the breadcrumb
            assert c.breadcrumb == "Big > Section"


# ---------------------------------------------------------------------------
# Cross-file deduplication
# ---------------------------------------------------------------------------


def _mk(content: str, source: str) -> MdChunk:
    return MdChunk(content=f"Header\n\n{content}", source=source, breadcrumb="Header")


class _FakeEmbedder:
    def embed(self, texts):
        import numpy as np

        vectors = []
        for text in texts:
            text = text.lower().strip()
            seed = sum(ord(ch) for ch in text) % 3
            vec = [0.0, 0.0, 0.0]
            vec[seed] = 1.0
            vectors.append(vec)
        return np.asarray(vectors, dtype=float)


class TestDedupeChunks:
    def test_no_dedupe_when_under_threshold_files(self):
        """Two identical chunks across two files should NOT be deduped (need 3+)."""
        chunks = [
            _mk("the quick brown fox jumps over the lazy dog every morning", "a.md"),
            _mk("the quick brown fox jumps over the lazy dog every morning", "b.md"),
        ]
        survivors, report = dedupe_chunks(chunks, min_files_for_dup=3)
        assert len(survivors) == 2
        assert report.removed_count == 0

    def test_dedupes_boilerplate_across_three_files(self):
        """Same blurb in 3+ files → keep one canonical, drop the rest."""
        body = "openjarvis runs entirely on your hardware no cloud needed local first"
        chunks = [
            _mk(body, "docs/index.md"),
            _mk(body, "docs/downloads.md"),
            _mk(body, "docs/getting-started/installation.md"),
        ]
        survivors, report = dedupe_chunks(chunks, min_files_for_dup=3)
        assert len(survivors) == 1
        # Most-specific source path wins (deepest)
        assert survivors[0].source == "docs/getting-started/installation.md"
        assert report.removed_count == 2
        assert len(report.groups) == 1
        grp = report.groups[0]
        assert grp.distinct_files == 3
        assert "docs/index.md" in grp.dropped_sources
        assert "docs/downloads.md" in grp.dropped_sources

    def test_keeps_distinct_content(self):
        """Genuinely different chunks must survive even with shared phrases."""
        chunks = [
            _mk(
                "install llamacpp with brew install llama.cpp then run llama-server",
                "a.md",
            ),
            _mk(
                "configure vllm with tensor parallelism and prefix caching",
                "b.md",
            ),
            _mk(
                "llama.cpp builds with cmake and supports cpu metal cuda rocm",
                "c.md",
            ),
        ]
        survivors, report = dedupe_chunks(chunks)
        assert len(survivors) == 3
        assert report.removed_count == 0

    def test_minor_edit_is_clustered_when_body_is_long_enough(self):
        """A one-word swap in a long boilerplate paragraph still clusters.

        At 5-grams a one-word change kills 5 n-grams; in a short 14-word
        sentence that's half the grams (Jaccard ~0.33 — below the 0.7
        threshold), but in real boilerplate paragraphs the change is a
        small fraction of total grams and the cluster still forms. This
        test uses a paragraph long enough to put Jaccard above 0.7.
        """
        common = (
            "openjarvis is a personal ai platform that runs entirely on your "
            "own hardware no cloud apis required by default the project is "
            "open source apache 2 licensed and supports llamacpp vllm sglang "
            "and llama cpp inference engines with auto detection of your "
            "available compute resources at startup so the right backend is "
            "picked without manual configuration in most cases"
        )
        # One-word change shouldn't break clustering on this length
        a = common + " choose the interface that suits you"
        b = common + " pick the interface that suits you"
        c = common + " select the interface that suits you"
        chunks = [_mk(a, "a.md"), _mk(b, "b.md"), _mk(c, "c.md")]
        survivors, report = dedupe_chunks(chunks)
        assert len(survivors) == 1, (
            f"got {len(survivors)} survivors — expected single cluster from boilerplate"
        )
        assert report.removed_count == 2

    def test_breadcrumb_difference_does_not_block_dedupe(self):
        """Identical body wrapped in different breadcrumbs still dedupes.

        Without stripping the breadcrumb prefix before n-gram extraction,
        chunks with the same body but different leading words (e.g.
        ``Downloads`` vs ``Installation``) would have lower Jaccard.
        """
        body = (
            "openjarvis runs entirely on your hardware no cloud needed "
            "local first foundation"
        )
        chunks = [
            MdChunk(
                content=f"Downloads\n\n{body}",
                source="docs/downloads.md",
                breadcrumb="Downloads",
            ),
            MdChunk(
                content=f"Installation\n\n{body}",
                source="docs/install.md",
                breadcrumb="Installation",
            ),
            MdChunk(
                content=f"Welcome\n\n{body}",
                source="docs/index.md",
                breadcrumb="Welcome",
            ),
        ]
        survivors, report = dedupe_chunks(chunks, min_files_for_dup=3)
        assert len(survivors) == 1, (
            f"got {len(survivors)} survivors: {[s.source for s in survivors]}"
        )
        assert report.removed_count == 2

    def test_path_specificity_tiebreaker(self):
        """When duplicates exist, the deepest path wins."""
        body = (
            "we use the orchestrator agent backed by tools and memory "
            "backends configured per recipe"
        )
        chunks = [
            _mk(body, "shallow.md"),
            _mk(body, "docs/middle.md"),
            _mk(body, "docs/getting-started/installation.md"),
        ]
        survivors, _ = dedupe_chunks(chunks, min_files_for_dup=3)
        assert len(survivors) == 1
        assert survivors[0].source == "docs/getting-started/installation.md"

    def test_empty_input(self):
        survivors, report = dedupe_chunks([])
        assert survivors == []
        assert report.input_count == 0
        assert report.output_count == 0

    def test_does_not_remove_more_than_corpus(self):
        """Sanity: removed_count <= input_count, output_count >= 1 per cluster."""
        body = "boilerplate about how openjarvis runs entirely on your hardware locally"
        chunks = [_mk(body, f"f{i}.md") for i in range(10)]
        survivors, report = dedupe_chunks(chunks, min_files_for_dup=3)
        # 10 files all duplicates → 1 survives
        assert len(survivors) == 1
        assert report.removed_count == 9
        assert report.output_count + report.removed_count == report.input_count


def test_dense_backend_delete_is_soft_and_live_count_accurate():
    backend = DenseMemory(embedder=_FakeEmbedder())
    doc_a = backend.store("alpha")
    doc_b = backend.store("beta")

    assert backend.count() == 2
    assert backend.delete(doc_a) is True
    assert backend.count() == 1
    assert backend.delete(doc_a) is False

    hits = backend.retrieve("beta", top_k=5)
    assert hits
    assert hits[0].metadata["doc_id"] == doc_b


def test_dense_delete_compacts_at_named_tombstone_threshold():
    backend = DenseMemory(embedder=_FakeEmbedder())
    doc_ids = backend.store_many([f"doc-{i}" for i in range(8)])

    assert backend.delete(doc_ids[0]) is True
    assert backend._matrix.shape[0] == 8
    assert backend.delete(doc_ids[1]) is True

    assert backend.count() == 6
    assert backend._matrix.shape[0] == 6
    assert backend._active == [True] * 6
    assert set(backend._id_to_index) == set(doc_ids[2:])


def test_dense_delete_all_resets_every_internal_collection():
    backend = DenseMemory(embedder=_FakeEmbedder())
    doc_ids = backend.store_many(["alpha", "beta", "gamma"])

    assert all(backend.delete(doc_id) for doc_id in doc_ids)

    assert backend.count() == 0
    assert backend._matrix is None
    assert backend._contents == []
    assert backend._sources == []
    assert backend._metadatas == []
    assert backend._doc_ids == []
    assert backend._active == []
    assert backend._id_to_index == {}
    assert backend.retrieve("alpha") == []


def test_dense_retrieve_masks_tombstones_without_copying_matrix_rows():
    import numpy as np

    class _NoRowIndexMatrix:
        def __init__(self, matrix):
            self._matrix = matrix
            self.shape = matrix.shape

        def __matmul__(self, other):
            return self._matrix @ other

        def __getitem__(self, key):
            raise AssertionError("retrieve must not advanced-index the matrix")

    backend = DenseMemory(embedder=_FakeEmbedder())
    doc_ids = backend.store_many([f"doc-{i}" for i in range(8)])
    deleted_id = doc_ids[0]
    assert backend.delete(deleted_id)
    backend._matrix = _NoRowIndexMatrix(np.asarray(backend._matrix))

    hits = backend.retrieve("doc-0", top_k=20)

    assert len(hits) == 7
    assert deleted_id not in {hit.metadata["doc_id"] for hit in hits}


def test_dense_concurrent_delete_and_retrieve_preserve_consistent_state():
    from concurrent.futures import ThreadPoolExecutor

    backend = DenseMemory(embedder=_FakeEmbedder())
    doc_ids = backend.store_many([f"doc-{i}" for i in range(64)])
    to_delete = doc_ids[:32]

    with ThreadPoolExecutor(max_workers=12) as pool:
        delete_futures = [pool.submit(backend.delete, doc_id) for doc_id in to_delete]
        read_futures = [
            pool.submit(backend.retrieve, "doc-63", top_k=64) for _ in range(32)
        ]

    assert all(future.result() is True for future in delete_futures)
    assert all(isinstance(future.result(), list) for future in read_futures)
    assert backend.count() == 32
    assert {
        hit.metadata["doc_id"] for hit in backend.retrieve("doc-63", top_k=64)
    } == set(doc_ids[32:])


# ---------------------------------------------------------------------------
# Retrieval quality tests (hermetic: deterministic hashing embedder)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def indexed_backend():
    """DenseMemory populated from the fixture corpus once per module."""
    backend = DenseMemory(embedder=HashingEmbedder())
    md_files = sorted(_FIXTURE_DIR.glob("*.md"))
    assert md_files, f"no fixtures at {_FIXTURE_DIR}"

    contents, sources, metadatas = [], [], []
    for f in md_files:
        for chunk in chunk_markdown(f.read_text(encoding="utf-8"), source=f.name):
            contents.append(chunk.content)
            sources.append(chunk.source)
            metadatas.append({"breadcrumb": chunk.breadcrumb})
    backend.store_many(contents, sources=sources, metadatas=metadatas)
    return backend


def test_index_built_with_expected_chunk_count(indexed_backend):
    # 4 fixture files with small sections should give a modest chunk count —
    # not 1 (indexing broken), not 100 (splitting gone wild).
    n = indexed_backend.count()
    assert 8 <= n <= 25, f"unexpected chunk count: {n}"


def test_exact_match_is_top_hit(indexed_backend):
    """A query lifted verbatim from the corpus should return that chunk at rank 1."""
    results = indexed_backend.retrieve("BM25 and FAISS for memory retrieval", top_k=3)
    assert results, "expected at least one hit"
    assert results[0].source == "memory.md"
    assert "bm25" in results[0].content.lower() or "faiss" in results[0].content.lower()
    assert results[0].score > 0.1, f"top score too low: {results[0].score}"


def test_paraphrase_matches_semantically(indexed_backend):
    """Lexical overlap on 'laptop' / 'gpu' should surface hardware/engines docs."""
    results = indexed_backend.retrieve(
        "can I run this on a laptop without a gpu?",
        top_k=3,
    )
    assert results, "expected at least one hit"
    topical = {r.source for r in results[:3]}
    assert topical & {"engines.md", "hardware.md"}, f"off-topic sources: {topical}"


def test_engine_query_finds_engines_doc(indexed_backend):
    """Query about inference engines should find engines.md."""
    results = indexed_backend.retrieve(
        "which inference engine backend is best for high throughput serving?",
        top_k=3,
    )
    assert results
    assert results[0].source == "engines.md"
    assert results[0].score > 0.1


def test_off_topic_query_scores_below_threshold(indexed_backend):
    """Disjoint-vocabulary queries must score near zero."""
    off_topic_queries = [
        "how do I bake a chocolate chip cookie",
        "what is the capital of Mongolia",
        "recommend me a pop song",
    ]
    for q in off_topic_queries:
        hits = indexed_backend.retrieve(q, top_k=1)
        assert hits, f"expected any hit for {q!r}"
        assert hits[0].score < 0.2, (
            f"off-topic query {q!r} scored {hits[0].score:.3f} — expected near zero"
        )


# ---------------------------------------------------------------------------
# API-level sanity
# ---------------------------------------------------------------------------


class TestDenseMemoryAPI:
    def test_store_and_delete(self):
        backend = DenseMemory(embedder=HashingEmbedder())
        doc_id = backend.store("the cat sat on the mat", source="a.txt")
        assert backend.count() == 1
        hits = backend.retrieve("where is the cat", top_k=1)
        assert hits and hits[0].metadata["doc_id"] == doc_id
        assert backend.delete(doc_id)
        assert backend.count() == 0
        assert not backend.delete(doc_id)

    def test_empty_retrieve(self):
        backend = DenseMemory(embedder=HashingEmbedder())
        assert backend.retrieve("anything", top_k=3) == []

    def test_clear(self):
        backend = DenseMemory(embedder=HashingEmbedder())
        backend.store("foo")
        backend.store("bar")
        backend.clear()
        assert backend.count() == 0
        assert backend.retrieve("foo", top_k=1) == []
