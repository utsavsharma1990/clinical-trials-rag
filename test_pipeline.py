"""
Tests for Clinical Trials RAG Pipeline
Run: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
from langchain.schema import Document

from src.rag_pipeline import (
    ClinicalTrialsLoader,
    ClinicalTrialsSplitter,
    VectorStoreManager,
)


# ─────────────────────────────────────────────
# LOADER TESTS
# ─────────────────────────────────────────────

class TestClinicalTrialsLoader:
    def test_load_sample_data_returns_documents(self):
        loader = ClinicalTrialsLoader()
        docs = loader.load_sample_data()
        assert len(docs) == 3
        assert all(isinstance(d, Document) for d in docs)

    def test_sample_docs_have_metadata(self):
        loader = ClinicalTrialsLoader()
        docs = loader.load_sample_data()
        for doc in docs:
            assert "source" in doc.metadata
            assert "trial_id" in doc.metadata
            assert "phase" in doc.metadata

    def test_sample_docs_have_content(self):
        loader = ClinicalTrialsLoader()
        docs = loader.load_sample_data()
        for doc in docs:
            assert len(doc.page_content) > 100

    def test_trial_ids_are_unique(self):
        loader = ClinicalTrialsLoader()
        docs = loader.load_sample_data()
        trial_ids = [d.metadata["trial_id"] for d in docs]
        assert len(trial_ids) == len(set(trial_ids))


# ─────────────────────────────────────────────
# SPLITTER TESTS
# ─────────────────────────────────────────────

class TestClinicalTrialsSplitter:
    def test_splits_documents(self):
        splitter = ClinicalTrialsSplitter(chunk_size=200, chunk_overlap=20)
        docs = [
            Document(
                page_content="A" * 500,
                metadata={"source": "test.txt"}
            )
        ]
        chunks = splitter.split_documents(docs)
        assert len(chunks) > 1

    def test_preserves_metadata(self):
        splitter = ClinicalTrialsSplitter(chunk_size=200, chunk_overlap=20)
        docs = [
            Document(
                page_content="This is a test document. " * 50,
                metadata={"source": "test.txt", "trial_id": "TEST001"}
            )
        ]
        chunks = splitter.split_documents(docs)
        for chunk in chunks:
            assert chunk.metadata.get("trial_id") == "TEST001"

    def test_chunk_size_respected(self):
        chunk_size = 300
        splitter = ClinicalTrialsSplitter(
            chunk_size=chunk_size,
            chunk_overlap=50
        )
        docs = [
            Document(
                page_content="Word " * 500,
                metadata={"source": "test.txt"}
            )
        ]
        chunks = splitter.split_documents(docs)
        # Allow some tolerance for overlap
        for chunk in chunks:
            assert len(chunk.page_content) <= chunk_size * 1.2

    def test_empty_documents_list(self):
        splitter = ClinicalTrialsSplitter()
        chunks = splitter.split_documents([])
        assert chunks == []


# ─────────────────────────────────────────────
# INTEGRATION TEST (no API key needed)
# ─────────────────────────────────────────────

class TestPipelineIntegration:
    def test_loader_to_splitter_pipeline(self):
        """Test that loader + splitter work together correctly."""
        loader = ClinicalTrialsLoader()
        splitter = ClinicalTrialsSplitter(chunk_size=500, chunk_overlap=50)

        docs = loader.load_sample_data()
        chunks = splitter.split_documents(docs)

        assert len(chunks) >= len(docs)  # Should have more chunks than docs
        assert all(isinstance(c, Document) for c in chunks)
        assert all(len(c.page_content) > 0 for c in chunks)

    def test_chunk_count_reasonable(self):
        """Verify we get a reasonable number of chunks from sample data."""
        loader = ClinicalTrialsLoader()
        splitter = ClinicalTrialsSplitter(chunk_size=500, chunk_overlap=100)

        docs = loader.load_sample_data()
        chunks = splitter.split_documents(docs)

        # 3 sample docs should produce between 5-30 chunks
        assert 5 <= len(chunks) <= 30
