"""
Simple FAISS-only retriever for faster operations without re-ranking.
"""

from typing import Optional, List
from pydantic import Field
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()

class SimpleFAISSRetriever(BaseRetriever):
    """
    Simple FAISS-based retriever for fast operations without complex re-ranking.
    """
    
    index_path: str = Field(default="rag_pipeline/artifacts/indexes/bge-b/faiss_g2048")
    embedding_model: Optional[HuggingFaceEmbeddings] = None
    faiss_store: Optional[FAISS] = None

    def __init__(self, **data):
        super().__init__(**data)

        # Initialize embedding model
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            object.__setattr__(
                self,
                "embedding_model",
                HuggingFaceEmbeddings(model_name="BAAI/bge-base-en"),
            )
            print("✅ Simple FAISS: Embedding model initialized")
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
            print(f"✅ Simple FAISS: FAISS index loaded from {self.index_path}")
        except Exception as e:
            print(f"⚠️ Could not load FAISS index: {e}")
            object.__setattr__(self, "faiss_store", None)

    def _get_relevant_documents(self, query: str) -> List[Document]:
        return self._simple_faiss_search(query)

    async def aget_relevant_documents(self, query: str) -> List[Document]:
        return self._simple_faiss_search(query)

    def _simple_faiss_search(self, query: str, top_k: int = 5) -> List[Document]:
        if not self.faiss_store:
            print("⚠️ Simple FAISS: Index not loaded.")
            return []

        results = self.faiss_store.similarity_search(query, k=top_k)
        print(f"🔍 Retrieved {len(results)} simple FAISS docs for query: '{query}'")

        # Print top 2 chunks for debugging
        for i, doc in enumerate(results[:2]):
            snippet = doc.page_content[:200].replace("\n", " ")
            print(f"[DEBUG] Doc {i+1}: {snippet}")
        return results

    def invoke(self, input: str, config=None, **kwargs) -> List[Document]:
        """Invoke method compatible with LangChain Runnable interface."""
        # LangChain passes the query as 'input' parameter in runnables
        query = input
        return self._get_relevant_documents(query)

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Direct similarity search method for compatibility."""
        if not self.faiss_store:
            print("⚠️ Simple FAISS: Index not loaded.")
            return []
        return self.faiss_store.similarity_search(query, k=k)