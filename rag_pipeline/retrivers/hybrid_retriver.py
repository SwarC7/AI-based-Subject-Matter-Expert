from typing import Optional, List, Tuple
from pydantic import Field
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
import numpy as np
import os
from dotenv import load_dotenv

load_dotenv()

class HybridRetriever(BaseRetriever):
    """
    Hybrid re-ranking retriever combining FAISS dense search with cross-encoder re-ranking
    and metadata-aware filtering to select the most relevant documents.
    """

    index_path: str = Field(default="rag_pipeline/artifacts/indexes/bge-b/faiss_g2048")
    embedding_model: Optional[HuggingFaceEmbeddings] = None
    faiss_store: Optional[FAISS] = None
    rerank_encoder: Optional[CrossEncoder] = None
    vector_weight: float = Field(default=0.3, description="Weight for vector similarity scores")
    rerank_weight: float = Field(default=0.7, description="Weight for reranking scores")
    vector_top_k: int = Field(default=20, description="Number of docs to retrieve from vector store for re-ranking")
    final_top_k: int = Field(default=5, description="Number of docs to return after re-ranking")

    def __init__(self, **data):
        super().__init__(**data)

        # Initialize embedding model
        try:
            object.__setattr__(
                self,
                "embedding_model",
                HuggingFaceEmbeddings(model_name="BAAI/bge-base-en"),
            )
        except Exception as e:
            print(f"⚠️ Could not initialize embedding model: {e}")
            object.__setattr__(self, "embedding_model", None)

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
            print(f"✅ FAISS index loaded from {self.index_path}")
        except Exception as e:
            print(f"⚠️ Could not load FAISS index: {e}")

        # Initialize re-ranking encoder
        try:
            object.__setattr__(
                self,
                "rerank_encoder",
                CrossEncoder("BAAI/bge-reranker-base"),
            )
            print("✅ BGE re-ranker initialized")
        except Exception as e:
            print(f"⚠️ Could not initialize re-ranking encoder: {e}")
            object.__setattr__(self, "rerank_encoder", None)

    def _get_relevant_documents(self, query: str) -> List[Document]:
        return self._hybrid_retrieval(query)

    async def aget_relevant_documents(self, query: str) -> List[Document]:
        return self._hybrid_retrieval(query)

    def _hybrid_retrieval(self, query: str) -> List[Document]:
        if not self.faiss_store:
            print("⚠️ FAISS index not loaded.")
            return []

        # Step 1: Get top-N documents from FAISS vector search (more than we need for re-ranking)
        initial_docs = self.faiss_store.similarity_search(query, k=self.vector_top_k)
        print(f"🔍 Retrieved {len(initial_docs)} FAISS docs for initial search: '{query}'")

        if not initial_docs or self.rerank_encoder is None:
            # Fall back to pure FAISS results if re-ranking not available
            return initial_docs[:self.final_top_k]

        # Step 2: Prepare pairs for re-ranking (query + document content)
        doc_texts = [doc.page_content for doc in initial_docs]
        query_doc_pairs = [(query, text) for text in doc_texts]

        # Step 3: Get re-ranking scores using cross-encoder
        try:
            rerank_scores = self.rerank_encoder.predict(query_doc_pairs)

            # Convert scores to numpy array if needed
            if isinstance(rerank_scores, (list, tuple)):
                rerank_scores = np.array(rerank_scores)
        except Exception as e:
            print(f"⚠️ Re-ranking failed: {e}, falling back to vector scores only")
            # Fall back to just the vector results
            return initial_docs[:self.final_top_k]

        # Step 4: Get vector similarity scores
        vector_scores = []
        if self.embedding_model:
            query_embedding = self.embedding_model.embed_query(query)
            for doc in initial_docs:
                doc_embedding = self.embedding_model.embed_query(doc.page_content[:500])
                from sklearn.metrics.pairwise import cosine_similarity
                similarity = cosine_similarity([query_embedding], [doc_embedding])[0][0]
                vector_scores.append(similarity)
        else:
            # Use the similarity scores from FAISS if available
            # Get similarity scores from the FAISS search results
            try:
                # Get documents with similarity scores
                _, scores = self.faiss_store.similarity_search_with_score(query, k=self.vector_top_k)
                # Convert negative distances to positive similarities (higher is better)
                vector_scores = [1.0 / (1.0 + abs(score)) for score in scores]
            except:
                # Fallback to equal scores
                vector_scores = [0.5] * len(initial_docs)

        # Step 5: Combine vector similarity and re-ranking scores with weights
        combined_scores = []
        for i in range(len(initial_docs)):
            combined_score = (
                self.vector_weight * vector_scores[i] +
                self.rerank_weight * float(rerank_scores[i])
            )
            combined_scores.append(combined_score)

        # Step 6: Sort documents by combined score and return top-k
        sorted_indices = np.argsort(combined_scores)[::-1]  # Sort in descending order
        top_indices = sorted_indices[:self.final_top_k]

        ranked_docs = [initial_docs[idx] for idx in top_indices]

        print(f"✅ Hybrid retrieval: returned {len(ranked_docs)} docs after re-ranking")

        # Print top 2 chunks for debugging
        for i, doc in enumerate(ranked_docs[:2]):
            snippet = doc.page_content[:200].replace("\n", " ")
            score_idx = top_indices[i]
            print(f"[DEBUG] Re-ranked Doc {i+1} (score: {combined_scores[score_idx]:.3f}): {snippet}")

        return ranked_docs

    def invoke(self, input: str, config=None, **kwargs) -> List[Document]:
        """Invoke method compatible with LangChain Runnable interface."""
        # LangChain passes the query as 'input' parameter in runnables
        query = input
        return self._get_relevant_documents(query)

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Direct similarity search method for compatibility."""
        if not self.faiss_store:
            print("⚠️ FAISS index not loaded.")
            return []

        # Temporarily update final_top_k to return requested k, then reset
        original_final_k = self.final_top_k
        self.final_top_k = k
        results = self._hybrid_retrieval(query)
        self.final_top_k = original_final_k
        return results
