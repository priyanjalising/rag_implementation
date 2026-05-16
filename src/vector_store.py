"""Vector database implementation using FAISS"""

import faiss
import numpy as np
from typing import List, Tuple, Dict, Any
import pickle
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS-based vector store for efficient similarity search"""
    
    def __init__(self, dimension=384, similarity_metric="cosine"):
        """
        Initialize vector store
        
        Args:
            dimension: Embedding dimension (384 for all-MiniLM-L6-v2)
            similarity_metric: "cosine" or "euclidean"
        """
        self.dimension = dimension
        self.similarity_metric = similarity_metric
        self.index = None
        self.documents = []
        self.metadata = []
        
        self._initialize_index()
    
    def _initialize_index(self):
        """Initialize FAISS index based on similarity metric"""
        if self.similarity_metric == "cosine":
            # Cosine similarity requires inner product with normalized vectors
            self.index = faiss.IndexFlatIP(self.dimension)
            logger.info("Initialized FAISS index for Cosine similarity (Inner Product)")
        elif self.similarity_metric == "euclidean":
            self.index = faiss.IndexFlatL2(self.dimension)
            logger.info("Initialized FAISS index for Euclidean distance (L2)")
        else:
            raise ValueError(f"Unknown similarity metric: {self.similarity_metric}")
    
    def normalize_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """Normalize vectors for cosine similarity"""
        if self.similarity_metric == "cosine":
            faiss.normalize_L2(vectors)
        return vectors
    
    def add_documents(self, embeddings: np.ndarray, documents: List[str], metadata: List[Dict] = None):
        """
        Add documents to the vector store
        
        Args:
            embeddings: numpy array of embeddings
            documents: list of text chunks
            metadata: optional metadata for each document
        """
        if len(embeddings) != len(documents):
            raise ValueError("Embeddings and documents length mismatch")
        
        # copy() because faiss.normalize_L2 mutates in place; we don't want to clobber the caller's array.
        embeddings_normalized = self.normalize_vectors(embeddings.copy())
        
        # Add to FAISS index
        self.index.add(embeddings_normalized)
        
        # Store documents and metadata
        self.documents.extend(documents)
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{} for _ in documents])
        
        logger.info(f"Added {len(documents)} documents. Total: {len(self.documents)}")
    
    def search(self, query_embedding: np.ndarray, k: int = 3) -> List[Tuple[str, float, Dict]]:
        """
        Search for similar documents
        
        Args:
            query_embedding: embedding of query
            k: number of results to return
        
        Returns:
            List of tuples (document_text, similarity_score, metadata)
        """
        if self.index.ntotal == 0:
            logger.warning("No documents in index")
            return []
        
        # Reshape query embedding if needed
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Normalize if using cosine similarity
        query_normalized = self.normalize_vectors(query_embedding.copy())
        
        # Search
        distances, indices = self.index.search(query_normalized, min(k, self.index.ntotal))
        
        # Convert distances to similarity scores
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1:
                if self.similarity_metric == "cosine":
                    # IndexFlatIP returns the raw inner product. On L2-normalized vectors this
                    # equals cosine similarity in [-1, 1]; rescale to [0, 1] for downstream readability.
                    similarity = float(distances[0][i])
                    similarity = (similarity + 1) / 2
                else:
                    # Euclidean distance: convert to similarity (smaller distance = more similar)
                    similarity = 1.0 / (1.0 + float(distances[0][i]))
                
                results.append((
                    self.documents[idx],
                    similarity,
                    self.metadata[idx]
                ))
        
        return results
    
    def save(self, path: str):
        """Save index and documents to disk"""
        os.makedirs(path, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, f"{path}/index.faiss")
        
        # Save documents and metadata
        with open(f"{path}/documents.pkl", "wb") as f:
            pickle.dump({
                'documents': self.documents,
                'metadata': self.metadata,
                'dimension': self.dimension,
                'similarity_metric': self.similarity_metric
            }, f)
        
        logger.info(f"Saved vector store to {path}")
    
    def load(self, path: str):
        """Load index and documents from disk"""
        # Load FAISS index
        self.index = faiss.read_index(f"{path}/index.faiss")
        
        # Load documents and metadata
        with open(f"{path}/documents.pkl", "rb") as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.metadata = data['metadata']
            self.dimension = data['dimension']
            self.similarity_metric = data['similarity_metric']
        
        logger.info(f"Loaded {len(self.documents)} documents from {path}")