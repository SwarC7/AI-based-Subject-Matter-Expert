"""
Intelligent re-ranking retriever that combines vector similarity with re-ranking
and metadata filtering to select the most relevant documents for the query.
"""

from typing import List, Optional, Union
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.cross_encoders import CrossEncoder
import numpy as np
from pydantic import BaseModel, Field
import os


class RerankRetrieverConfig(BaseModel):
    """Configuration for the re-ranking retriever."""
    # FAISS parameters
    vector_top_k: int = Field(default=20, description="Number of documents to retrieve from vector store")
    
    # Reranking parameters
    rerank_top_k: int = Field(default=5, description="Number of documents to return after re-ranking")
    
    # Cross-encoder model for re-ranking
    rerank_model_name: str = Field(default="BAAI/bge-reranker-base", description="Model name for cross-encoder re-ranking")
    
    # Weight for combining vector similarity and reranking scores
    vector_weight: float = Field(default=0.3, description="Weight for vector similarity scores")
    rerank_weight: float = Field(default=0.7, description="Weight for reranking scores")
    
    # Metadata filtering options
    min_subject_score: float = Field(default=0.5, description="Minimum subject relevance score")


class RerankRetriever(BaseRetriever):
    """
    Intelligent retriever that combines FAISS vector search with cross-encoder re-ranking
    and metadata-aware filtering to select the most relevant documents.
    """

    index_path: str = Field(default="rag_pipeline/artifacts/indexes/bge-b/faiss_g2048")
    embedding_model: Optional[HuggingFaceEmbeddings] = None
    rerank_encoder: Optional[CrossEncoder] = None
    config: RerankRetrieverConfig = Field(default_factory=RerankRetrieverConfig)
    faiss_store: Optional[FAISS] = None

    def __init__(self, **data):
        super().__init__(**data)

        # Set configuration from data
        config_data = {k: v for k, v in data.items() if k in RerankRetrieverConfig.__fields__}
        self.config = RerankRetrieverConfig(**config_data)

        # Initialize embedding model
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            object.__setattr__(
                self,
                "embedding_model",
                HuggingFaceEmbeddings(model_name="BAAI/bge-base-en"),
            )
        except Exception as e:
            print(f"⚠️ Could not initialize embedding model: {e}")
            object.__setattr__(self, "embedding_model", None)

        # Initialize re-ranking encoder
        try:
            from langchain_community.cross_encoders import CrossEncoder
            object.__setattr__(
                self,
                "rerank_encoder",
                CrossEncoder(self.config.rerank_model_name),
            )
        except Exception as e:
            print(f"⚠️ Could not initialize re-ranking encoder: {e}")
            object.__setattr__(self, "rerank_encoder", None)

        # Load FAISS index
        try:
            object.__setattr__(
                self,
                "faiss_store",
                FAISS.load_local(
                    self.index_path,
                    self.embedding_model,
                    allow_dangerous_deserialization=True,
                ),
            )
            print(f"✅ Re-ranking retriever: FAISS index loaded from {self.index_path}")
        except Exception as e:
            print(f"⚠️ Could not load FAISS index: {e}")
            object.__setattr__(self, "faiss_store", None)

    def _get_relevant_documents(self, query: str) -> List[Document]:
        """Get relevant documents using intelligent re-ranking."""
        if not self.faiss_store:
            print("⚠️ FAISS index not loaded.")
            return []
        
        # Step 1: Get top-N documents from FAISS vector search
        initial_docs = self.faiss_store.similarity_search(query, k=self.config.vector_top_k)
        print(f"[RERANK] Retrieved {len(initial_docs)} docs from vector store for query: '{query[:50]}...'")
        
        if not initial_docs:
            return []
        
        # Step 2: Prepare pairs for re-ranking (query + document content)
        doc_texts = [doc.page_content for doc in initial_docs]
        query_doc_pairs = [(query, text) for text in doc_texts]
        
        # Step 3: Get re-ranking scores using cross-encoder
        rerank_scores = self.rerank_encoder.predict(query_doc_pairs)
        
        # Convert scores to numpy array if needed
        if isinstance(rerank_scores, (list, tuple)):
            rerank_scores = np.array(rerank_scores)
        
        # Step 4: Get vector similarity scores (these come with FAISS results)
        # In FAISS, distances are available, so convert to similarity (higher = more similar)
        vector_distances = []
        for doc in initial_docs:
            # Extract distance from the document's metadata or other source
            # For FAISS, this would need to be handled differently
            # We'll use a simple approach here - in practice you'd extract the similarity scores
            vector_distances.append(0.5)  # Placeholder - in real implementation, this would be actual vector similarity
        
        # Calculate vector similarity scores using embeddings
        vector_scores = []
        if self.embedding_model:
            query_embedding = self.embedding_model.embed_query(query)
            for doc in initial_docs:
                doc_embedding = self.embedding_model.embed_query(doc.page_content[:500])  # Use first 500 chars
                # Calculate cosine similarity
                from sklearn.metrics.pairwise import cosine_similarity
                similarity = cosine_similarity([query_embedding], [doc_embedding])[0][0]
                vector_scores.append(similarity)
        else:
            # Fallback if embedding model not available
            vector_scores = [0.5] * len(initial_docs)  # Equal scores as fallback
        
        # Step 5: Combine vector similarity and re-ranking scores with weights
        combined_scores = []
        for i in range(len(initial_docs)):
            combined_score = (
                self.config.vector_weight * vector_scores[i] +
                self.config.rerank_weight * float(rerank_scores[i])
            )
            combined_scores.append(combined_score)
        
        # Step 6: Sort documents by combined score
        sorted_indices = np.argsort(combined_scores)[::-1]  # Sort in descending order
        
        # Step 7: Apply metadata filtering and select top-K
        filtered_docs = []
        for idx in sorted_indices:
            doc = initial_docs[idx]
            
            # Apply metadata filters if needed
            subject_relevance = self._calculate_subject_relevance(query, doc)
            if subject_relevance >= self.config.min_subject_score:
                filtered_docs.append({
                    'doc': doc,
                    'score': combined_scores[idx],
                    'vector_score': vector_scores[idx],
                    'rerank_score': float(rerank_scores[idx]),
                    'subject_relevance': subject_relevance
                })
        
        # Step 8: Return top-k documents after filtering and re-ranking
        top_docs = [item['doc'] for item in filtered_docs[:self.config.rerank_top_k]]
        
        print(f"[RERANK] Returned {len(top_docs)} most relevant docs after re-ranking and filtering")
        return top_docs

    def _calculate_subject_relevance(self, query: str, doc: Document) -> float:
        """
        Calculate subject relevance based on metadata (chapter, subject, etc.)
        """
        # Simple subject matching score
        doc_subject = doc.metadata.get('subject', '').lower()
        doc_chapter = doc.metadata.get('chapter', '')
        
        query_lower = query.lower()
        
        score = 0.0
        # Increase score if query keywords match subject
        if 'heart' in query_lower and 'heart' in doc_subject:
            score += 0.4
        elif 'cardiovascular' in query_lower and 'cardiovascular' in doc_subject:
            score += 0.4
        elif 'anatomy' in query_lower and 'anatomy' in doc_subject:
            score += 0.3
        elif 'physiology' in query_lower and 'physiology' in doc_subject:
            score += 0.3
        
        # Increase score if chapter is relevant to query
        if query_lower.startswith('chapter') or any(str(chap) in query_lower for chap in [str(doc_chapter)] if doc_chapter else []):
            score += 0.2
        
        return min(score, 1.0)  # Cap at 1.0

    async def aget_relevant_documents(self, query: str) -> List[Document]:
        """Async version of get_relevant_documents."""
        return self._get_relevant_documents(query)

    def invoke(self, query: str, top_k: int = None, config=None) -> List[Document]:
        """Invoke method to retrieve documents with optional custom top_k."""
        if top_k:
            original_top_k = self.config.rerank_top_k
            self.config.rerank_top_k = top_k
            result = self._get_relevant_documents(query)
            self.config.rerank_top_k = original_top_k
            return result
        return self._get_relevant_documents(query)