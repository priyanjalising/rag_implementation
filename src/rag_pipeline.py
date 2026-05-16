"""Main RAG pipeline orchestrating ingestion and retrieval"""

from typing import List, Dict, Any
import logging
from src.embedding import EmbeddingModel
from src.vector_store import VectorStore
from src.retrieval import RawVectorSearch, AIEnhancedRetrieval

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestrates document ingestion and retrieval"""
    
    def __init__(self, embedding_model=None, vector_store=None, use_mock=True):
        self.embedding_model = embedding_model or EmbeddingModel(use_mock=use_mock)
        self.vector_store = vector_store or VectorStore()
        self.strategy_a = RawVectorSearch(self.embedding_model, self.vector_store)
        self.strategy_b = AIEnhancedRetrieval(self.embedding_model, self.vector_store)
    
    def chunk_documents_overlapping(self, documents: List[str], chunk_size: int = 500, overlap_sentences: int = 2) -> List[str]:
        """
        Create overlapping chunks from documents.
        
        Args:
            documents: List of raw text documents
            chunk_size: Maximum characters per chunk
            overlap_sentences: Number of sentences from previous chunk to carry over
        
        Returns:
            List of text chunks
        """
        chunks = []
        
        for doc in documents:
            # Split into sentences (simple period + space heuristic)
            sentences = doc.split('. ')
            # Restore periods for sentences that lost them (except last)
            sentences = [s + '.' if i < len(sentences) - 1 else s for i, s in enumerate(sentences)]
            
            if not sentences:
                continue
            
            # Build chunks with overlap
            current_chunk = []
            current_len = 0
            
            i = 0
            while i < len(sentences):
                sentence = sentences[i]
                sentence_len = len(sentence)
                
                # If adding this sentence would exceed chunk_size, finalize current chunk
                if current_len + sentence_len > chunk_size and current_chunk:
                    # Save current chunk
                    chunk_text = ' '.join(current_chunk).strip()
                    chunks.append(chunk_text)
                    
                    # Start new chunk with overlapping sentences (last `overlap_sentences` from previous chunk)
                    overlap = current_chunk[-overlap_sentences:] if overlap_sentences > 0 else []
                    current_chunk = overlap.copy()
                    current_len = sum(len(s) for s in current_chunk)
                    # Do NOT increment i; re-evaluate current sentence with the new chunk
                    continue
                
                # Add sentence to current chunk
                current_chunk.append(sentence)
                current_len += sentence_len
                i += 1
            
            # Add remaining chunk if any
            if current_chunk:
                chunks.append(' '.join(current_chunk).strip())
        
        logger.info(f"Created {len(chunks)} overlapping chunks from {len(documents)} documents")
        return chunks
        
    def ingest(self, documents: List[str], metadata: List[Dict] = None):
        """Ingest documents into the vector store"""
        logger.info(f"Ingesting {len(documents)} documents")
        
        chunks = self.chunk_documents_overlapping(documents)
        
        # Generate embeddings
        embeddings = self.embedding_model.embed(chunks)
        
        # Add to vector store
        self.vector_store.add_documents(embeddings, chunks, metadata)
        
        logger.info("Ingestion complete")
    
    def compare_strategies(self, query: str, k: int = 3) -> Dict[str, Any]:
        """Compare both retrieval strategies for a given query"""
        
        # Retrieve with both strategies
        results_a = self.strategy_a.retrieve(query, k)
        results_b = self.strategy_b.retrieve(query, k)
        
        # Prepare comparison
        comparison = {
            "query": query,
            "strategy_a": {
                "name": "Raw Vector Search",
                "results": [
                    {
                        "rank": i+1,
                        "text": text[:200] + "..." if len(text) > 200 else text,
                        "similarity_score": round(score, 3),
                        "full_text": text
                    }
                    for i, (text, score, meta) in enumerate(results_a)
                ]
            },
            "strategy_b": {
                "name": "AI-Enhanced Retrieval",
                "results": [
                    {
                        "rank": i+1,
                        "text": text[:200] + "..." if len(text) > 200 else text,
                        "similarity_score": round(score, 3),
                        "full_text": text
                    }
                    for i, (text, score, meta) in enumerate(results_b)
                ]
            }
        }
        
        return comparison