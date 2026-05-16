"""Pytest suite for retrieval testing"""

import pytest
from unittest.mock import Mock, patch
import numpy as np
from src.embedding import EmbeddingModel, MockGenerativeModel
from src.vector_store import VectorStore
from src.retrieval import RawVectorSearch, AIEnhancedRetrieval


class TestRetrievalStrategies:
    
    @pytest.fixture
    def embedding_model(self):
        return EmbeddingModel(use_mock=True)
    
    @pytest.fixture
    def vector_store(self):
        store = VectorStore(dimension=384)
        # Add test documents
        docs = ["test document 1", "test document 2"]
        embeddings = np.random.rand(2, 384).astype(np.float32)
        store.add_documents(embeddings, docs)
        return store
    
    @pytest.fixture
    def raw_search(self, embedding_model, vector_store):
        return RawVectorSearch(embedding_model, vector_store)
    
    @pytest.fixture
    def ai_search(self, embedding_model, vector_store):
        return AIEnhancedRetrieval(embedding_model, vector_store)
    
    def test_raw_vector_search_returns_results(self, raw_search):
        results = raw_search.retrieve("test query", k=2)
        assert len(results) <= 2
        assert all(len(r) == 3 for r in results)  # text, score, metadata
    
    def test_ai_enhanced_retrieval_expands_query(self, ai_search):
        expanded = ai_search.expand_query("How does the system handle peak load?")
        assert "peak load" in expanded
        assert len(expanded) > len("How does the system handle peak load?")
    
    @patch('src.retrieval.MockGenerativeModel')
    def test_mock_model_called(self, mock_model_class, ai_search):
        mock_model = Mock()
        mock_model.generate_content.return_value = "expanded query"
        mock_model_class.return_value = mock_model
        
        ai_search.generative_model = mock_model
        ai_search.retrieve("test query")
        
        mock_model.generate_content.assert_called_once_with("test query")
    
    def test_strategy_comparison_consistency(self, raw_search, ai_search):
        query = "test query"
        results_a = raw_search.retrieve(query, k=2)
        results_b = ai_search.retrieve(query, k=2)
        
        # Both should return lists of results
        assert isinstance(results_a, list)
        assert isinstance(results_b, list)
        
        # Scores should be between 0 and 1
        for _, score, _ in results_a + results_b:
            assert 0 <= score <= 1


class TestMockGCPBehavior:
    
    def test_mock_embedding_model_interface(self):
        """Test that mock mimics Vertex AI embedding behavior"""
        model = EmbeddingModel(use_mock=True)
        embedding = model.embed_single("test text")
        
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape[0] == 384  # all-MiniLM-L6-v2 dimension
    
    def test_mock_generative_model_returns_expanded_query(self):
        model = MockGenerativeModel()
        
        test_queries = [
            "How does the system handle peak load?",
            "What are the security implications?"
        ]
        
        for query in test_queries:
            expanded = model.generate_content(query)
            assert isinstance(expanded, str)
            assert len(expanded) >= len(query)