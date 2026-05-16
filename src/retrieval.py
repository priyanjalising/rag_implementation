"""Retrieval strategies for semantic search"""

from typing import List, Tuple, Dict
import numpy as np
from src.embedding import EmbeddingModel, MockGenerativeModel
from src.vector_store import VectorStore
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RetrievalStrategy:
    """Base class for retrieval strategies"""
    
    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
    
    def retrieve(self, query: str, k: int = 3) -> List[Tuple[str, float, Dict]]:
        """Retrieve relevant documents for query"""
        raise NotImplementedError


class RawVectorSearch(RetrievalStrategy):
    """Strategy A: Direct embedding-based similarity search"""
    
    def retrieve(self, query: str, k: int = 3) -> List[Tuple[str, float, Dict]]:
        logger.info(f"Strategy A (Raw Vector Search) for: '{query}'")
        
        # Generate embedding for raw query
        query_embedding = self.embedding_model.embed_single(query)
        
        # Perform similarity search
        results = self.vector_store.search(query_embedding, k)
        
        return results


class AIEnhancedRetrieval(RetrievalStrategy):
    """Strategy B: Query expansion/rewriting before embedding search"""
    
    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore, 
                 generative_model: MockGenerativeModel = None):
        super().__init__(embedding_model, vector_store)
        self.generative_model = generative_model or MockGenerativeModel()
    
    def expand_query(self, query: str) -> str:
        """Expand/rewrite query using generative model"""
        expanded = self.generative_model.generate_content(query)
        logger.info(f"Query expansion: '{query}' -> '{expanded}'")
        return expanded
    
    def retrieve(self, query: str, k: int = 3) -> List[Tuple[str, float, Dict]]:
        logger.info(f"Strategy B (AI-Enhanced Retrieval) for: '{query}'")
        
        # Expand/rewrite query
        expanded_query = self.expand_query(query)
        
        # Generate embedding for expanded query
        query_embedding = self.embedding_model.embed_single(expanded_query)
        
        # Perform similarity search
        results = self.vector_store.search(query_embedding, k)
        
        return results