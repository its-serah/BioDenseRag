"""
Biomedical knowledge retrieval using BioClinicalBERT embeddings and FAISS
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional, Tuple
import logging
from pathlib import Path
import pickle

from biorag.retrieval.pubmed_client import PubMedClient
from biorag.retrieval.umls_client import UMLSClient
from biorag.data.preprocessing.features import create_text_summary

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BiomedicalEmbedder:
    """Embed biomedical text using BioClinicalBERT"""
    
    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        device: str = "cuda"
    ):
        """
        Args:
            model_name: HuggingFace model name
            device: 'cuda' or 'cpu'
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name
    
    def embed(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Embed list of texts
        
        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
            normalize: L2 normalize embeddings
        
        Returns:
            Embeddings array (n_texts, embedding_dim)
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=normalize
        )
        return embeddings


class BiomedicalRetriever:
    """
    Retrieval-augmented generation system for biomedical sensor data
    Combines PubMed, UMLS, and sensor feature summaries
    """
    
    def __init__(
        self,
        embedder: Optional[BiomedicalEmbedder] = None,
        pubmed_client: Optional[PubMedClient] = None,
        umls_client: Optional[UMLSClient] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.5
    ):
        """
        Args:
            embedder: BioClinicalBERT embedder
            pubmed_client: PubMed API client
            umls_client: UMLS API client
            top_k: Number of documents to retrieve
            similarity_threshold: Minimum similarity score
        """
        self.embedder = embedder or BiomedicalEmbedder()
        self.pubmed_client = pubmed_client
        self.umls_client = umls_client
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        
        # Knowledge base storage
        self.documents: List[Dict] = []
        self.document_embeddings: Optional[np.ndarray] = None
        self.faiss_index: Optional[faiss.Index] = None
    
    def formulate_query(
        self,
        sensor_features: Dict,
        sensor_type: str
    ) -> str:
        """
        Formulate retrieval query from sensor features
        
        Args:
            sensor_features: Extracted sensor features
            sensor_type: Type of sensor
        
        Returns:
            Query string
        """
        # Create human-readable summary
        summary = create_text_summary(sensor_features, sensor_type)
        
        # Add biomedical context terms based on sensor type
        if sensor_type == 'ecg':
            context = "electrocardiogram cardiac arrhythmia heart rate variability"
        elif sensor_type == 'ppg':
            context = "photoplethysmography pulse rate perfusion cardiovascular"
        elif sensor_type == 'impedance':
            context = "bioelectrical impedance hydration body composition tissue conductivity"
        else:
            context = "physiological monitoring biosignal"
        
        query = f"{summary} {context}"
        return query
    
    def retrieve_from_pubmed(
        self,
        query: str,
        max_results: int = 10
    ) -> List[Dict]:
        """Retrieve articles from PubMed"""
        if not self.pubmed_client:
            logger.warning("PubMed client not configured")
            return []
        
        articles = self.pubmed_client.retrieve(query, max_results=max_results)
        return articles
    
    def retrieve_from_umls(
        self,
        query: str,
        max_results: int = 5
    ) -> List[Dict]:
        """Retrieve concepts from UMLS"""
        if not self.umls_client:
            logger.warning("UMLS client not configured")
            return []
        
        concepts = self.umls_client.search_concepts(query, max_results=max_results)
        
        # Convert to document format
        documents = []
        for concept in concepts:
            text = f"{concept['name']} (CUI: {concept['cui']})"
            documents.append({
                'text': text,
                'source': 'UMLS',
                'cui': concept['cui'],
                'semantic_types': concept['semantic_types']
            })
        
        return documents
    
    def build_knowledge_base(
        self,
        sensor_features: Dict,
        sensor_type: str
    ):
        """
        Build knowledge base from PubMed and UMLS
        
        Args:
            sensor_features: Sensor features
            sensor_type: Sensor type
        """
        query = self.formulate_query(sensor_features, sensor_type)
        logger.info(f"Retrieval query: {query}")
        
        # Retrieve from both sources
        pubmed_docs = self.retrieve_from_pubmed(query, max_results=self.top_k)
        umls_docs = self.retrieve_from_umls(query, max_results=3)
        
        # Combine documents
        self.documents = []
        for article in pubmed_docs:
            self.documents.append({
                'text': article['text'],
                'source': 'PubMed',
                'pmid': article['pmid'],
                'title': article['title']
            })
        
        self.documents.extend(umls_docs)
        
        if not self.documents:
            logger.warning("No documents retrieved")
            return
        
        # Embed documents
        texts = [doc['text'] for doc in self.documents]
        self.document_embeddings = self.embedder.embed(texts)
        
        # Build FAISS index
        dim = self.document_embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)  # Inner product for cosine similarity
        self.faiss_index.add(self.document_embeddings)
        
        logger.info(f"Built knowledge base with {len(self.documents)} documents")
    
    def retrieve(
        self,
        sensor_features: Dict,
        sensor_type: str,
        rebuild_kb: bool = True
    ) -> List[Dict]:
        """
        Retrieve relevant biomedical knowledge
        
        Args:
            sensor_features: Sensor features
            sensor_type: Sensor type
            rebuild_kb: Rebuild knowledge base for this query
        
        Returns:
            List of retrieved documents with similarity scores
        """
        if rebuild_kb or not self.documents:
            self.build_knowledge_base(sensor_features, sensor_type)
        
        if not self.documents or self.faiss_index is None:
            return []
        
        # Create query embedding
        query_text = self.formulate_query(sensor_features, sensor_type)
        query_embedding = self.embedder.embed([query_text])[0:1]
        
        # Search
        k = min(self.top_k, len(self.documents))
        similarities, indices = self.faiss_index.search(query_embedding, k)
        
        # Filter by threshold and format results
        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if sim >= self.similarity_threshold:
                doc = self.documents[idx].copy()
                doc['similarity'] = float(sim)
                results.append(doc)
        
        logger.info(f"Retrieved {len(results)} documents above threshold {self.similarity_threshold}")
        return results
    
    def save(self, path: str):
        """Save retriever state"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        with open(path / "retriever_state.pkl", 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'document_embeddings': self.document_embeddings,
                'top_k': self.top_k,
                'similarity_threshold': self.similarity_threshold
            }, f)
        
        if self.faiss_index:
            faiss.write_index(self.faiss_index, str(path / "faiss.index"))
    
    def load(self, path: str):
        """Load retriever state"""
        path = Path(path)
        
        with open(path / "retriever_state.pkl", 'rb') as f:
            state = pickle.load(f)
            self.documents = state['documents']
            self.document_embeddings = state['document_embeddings']
            self.top_k = state['top_k']
            self.similarity_threshold = state['similarity_threshold']
        
        index_path = path / "faiss.index"
        if index_path.exists():
            self.faiss_index = faiss.read_index(str(index_path))
