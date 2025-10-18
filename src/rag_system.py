"""
RAG (Retrieval-Augmented Generation) system for medical records.
Uses ChromaDB for vector storage and retrieval of medical documents.
"""

import os
import uuid
import logging
import hashlib
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime
from dataclasses import dataclass, asdict

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Represents a chunk of a medical document."""
    id: str
    content: str
    metadata: Dict[str, Any]
    document_id: str
    chunk_index: int
    embedding: Optional[List[float]] = None


@dataclass
class MedicalDocument:
    """Represents a complete medical document."""
    id: str
    filename: str
    content: str
    metadata: Dict[str, Any]
    patient_name: str
    document_type: str
    date_added: datetime
    file_hash: str


class MedicalRAGSystem:
    """
    RAG system specifically designed for medical records management.
    Provides secure, offline document storage and retrieval.
    """
    
    def __init__(
        self,
        persist_directory: str = "./data/vector_db",
        collection_name: str = "medical_records",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # Initialize ChromaDB
        self._initialize_chromadb()
    
    def _initialize_chromadb(self):
        """Initialize ChromaDB client and collection."""
        try:
            # Create directory if it doesn't exist
            os.makedirs(self.persist_directory, exist_ok=True)
            
            # Initialize ChromaDB client with persistence
            self.chroma_client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,  # Privacy: disable telemetry
                    allow_reset=True
                )
            )
            
            # Get or create collection
            self.collection = self.chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Medical records vector database"}
            )
            
            logger.info(f"ChromaDB initialized with collection: {self.collection_name}")
            logger.info(f"Current collection size: {self.collection.count()}")
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    def _calculate_file_hash(self, content: str) -> str:
        """Calculate hash of file content for duplicate detection."""
        return hashlib.sha256(content.encode()).hexdigest()
    
    def _chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks for better retrieval.
        
        Args:
            text: Text content to chunk
            
        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # If we're not at the end, try to break at a sentence or paragraph
            if end < len(text):
                # Look for sentence endings near the chunk boundary
                for delimiter in ['\n\n', '. ', '! ', '? ']:
                    last_delimiter = text.rfind(delimiter, start, end)
                    if last_delimiter != -1:
                        end = last_delimiter + len(delimiter)
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            
            # Prevent infinite loop
            if start >= len(text):
                break
        
        return chunks
    
    def add_document(
        self,
        content: str,
        filename: str,
        patient_name: str,
        document_type: str = "general",
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a medical document to the RAG system.
        
        Args:
            content: Document text content
            filename: Original filename
            patient_name: Patient name
            document_type: Type of medical document
            metadata: Additional metadata
            
        Returns:
            Document ID
        """
        # Calculate file hash for duplicate detection
        file_hash = self._calculate_file_hash(content)
        
        # Check if document already exists
        existing_docs = self.collection.get(
            where={"file_hash": file_hash}
        )
        
        if existing_docs['ids']:
            logger.warning(f"Document {filename} already exists (duplicate content)")
            return existing_docs['ids'][0]
        
        # Create document ID
        doc_id = str(uuid.uuid4())
        
        # Prepare metadata
        doc_metadata = {
            "filename": filename,
            "patient_name": patient_name,
            "document_type": document_type,
            "date_added": datetime.now().isoformat(),
            "file_hash": file_hash,
            "content_length": len(content)
        }
        
        if metadata:
            doc_metadata.update(metadata)
        
        # Chunk the document
        chunks = self._chunk_text(content)
        logger.info(f"Split document into {len(chunks)} chunks")
        
        # Process chunks
        chunk_ids = []
        chunk_contents = []
        chunk_metadatas = []
        chunk_embeddings = []
        
        for i, chunk_content in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            
            # Create chunk metadata
            chunk_metadata = doc_metadata.copy()
            chunk_metadata.update({
                "chunk_index": i,
                "total_chunks": len(chunks),
                "document_id": doc_id,
                "chunk_id": chunk_id
            })
            
            # Generate embedding
            embedding = self.embedding_model.encode(chunk_content).tolist()
            
            chunk_ids.append(chunk_id)
            chunk_contents.append(chunk_content)
            chunk_metadatas.append(chunk_metadata)
            chunk_embeddings.append(embedding)
        
        # Add to ChromaDB
        try:
            self.collection.add(
                ids=chunk_ids,
                documents=chunk_contents,
                metadatas=chunk_metadatas,
                embeddings=chunk_embeddings
            )
            
            logger.info(f"Successfully added document {filename} for patient {patient_name}")
            return doc_id
            
        except Exception as e:
            logger.error(f"Failed to add document to ChromaDB: {e}")
            raise
    
    def search_documents(
        self,
        query: str,
        patient_name: Optional[str] = None,
        document_type: Optional[str] = None,
        n_results: int = 5,
        min_similarity: float = 0.1
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant medical documents.
        
        Args:
            query: Search query
            patient_name: Optional patient name filter
            document_type: Optional document type filter
            n_results: Maximum number of results
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of relevant document chunks with metadata
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode(query).tolist()
        
        # Prepare filters
        where_filter = {}
        if patient_name:
            where_filter["patient_name"] = patient_name
        if document_type:
            where_filter["document_type"] = document_type
        
        try:
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where_filter if where_filter else None,
                include=["documents", "metadatas", "distances"]
            )
            
            # Process results
            search_results = []
            
            if results['ids'] and results['ids'][0]:
                for i, doc_id in enumerate(results['ids'][0]):
                    distance = results['distances'][0][i]
                    similarity = 1 - distance  # Convert distance to similarity
                    
                    if similarity >= min_similarity:
                        result = {
                            "id": doc_id,
                            "content": results['documents'][0][i],
                            "metadata": results['metadatas'][0][i],
                            "similarity": similarity,
                            "distance": distance
                        }
                        search_results.append(result)
            
            logger.info(f"Found {len(search_results)} relevant documents for query: {query[:50]}...")
            return search_results
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def get_patient_documents(self, patient_name: str) -> List[Dict[str, Any]]:
        """Get all documents for a specific patient."""
        try:
            results = self.collection.get(
                where={"patient_name": patient_name},
                include=["documents", "metadatas"]
            )
            
            # Group chunks by document
            documents = {}
            
            if results['ids']:
                for i, chunk_id in enumerate(results['ids']):
                    metadata = results['metadatas'][i]
                    doc_id = metadata.get('document_id', chunk_id.split('_chunk_')[0])
                    
                    if doc_id not in documents:
                        documents[doc_id] = {
                            "document_id": doc_id,
                            "filename": metadata.get('filename', 'unknown'),
                            "document_type": metadata.get('document_type', 'general'),
                            "date_added": metadata.get('date_added'),
                            "chunks": []
                        }
                    
                    documents[doc_id]["chunks"].append({
                        "chunk_id": chunk_id,
                        "content": results['documents'][i],
                        "chunk_index": metadata.get('chunk_index', 0)
                    })
            
            # Sort chunks within each document
            for doc in documents.values():
                doc["chunks"].sort(key=lambda x: x["chunk_index"])
            
            return list(documents.values())
            
        except Exception as e:
            logger.error(f"Failed to get patient documents: {e}")
            return []
    
    def delete_document(self, document_id: str) -> bool:
        """Delete a document and all its chunks."""
        try:
            # Find all chunks for this document
            results = self.collection.get(
                where={"document_id": document_id},
                include=["metadatas"]
            )
            
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                logger.info(f"Deleted document {document_id} and {len(results['ids'])} chunks")
                return True
            else:
                logger.warning(f"Document {document_id} not found")
                return False
                
        except Exception as e:
            logger.error(f"Failed to delete document: {e}")
            return False
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the document collection."""
        try:
            count = self.collection.count()
            
            # Get sample of documents to analyze
            sample_results = self.collection.get(limit=min(100, count), include=["metadatas"])
            
            stats = {
                "total_chunks": count,
                "total_documents": 0,
                "patients": set(),
                "document_types": {},
                "date_range": {"earliest": None, "latest": None}
            }
            
            if sample_results['metadatas']:
                document_ids = set()
                
                for metadata in sample_results['metadatas']:
                    # Count unique documents
                    doc_id = metadata.get('document_id')
                    if doc_id:
                        document_ids.add(doc_id)
                    
                    # Count patients
                    patient = metadata.get('patient_name')
                    if patient:
                        stats["patients"].add(patient)
                    
                    # Count document types
                    doc_type = metadata.get('document_type', 'unknown')
                    stats["document_types"][doc_type] = stats["document_types"].get(doc_type, 0) + 1
                    
                    # Track date range
                    date_added = metadata.get('date_added')
                    if date_added:
                        if not stats["date_range"]["earliest"] or date_added < stats["date_range"]["earliest"]:
                            stats["date_range"]["earliest"] = date_added
                        if not stats["date_range"]["latest"] or date_added > stats["date_range"]["latest"]:
                            stats["date_range"]["latest"] = date_added
                
                stats["total_documents"] = len(document_ids)
                stats["patients"] = list(stats["patients"])
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get collection stats: {e}")
            return {}
    
    def backup_collection(self, backup_path: str) -> bool:
        """Create a backup of the collection."""
        try:
            # Export all data
            all_data = self.collection.get(include=["documents", "metadatas", "embeddings"])
            
            backup_data = {
                "collection_name": self.collection_name,
                "backup_date": datetime.now().isoformat(),
                "data": all_data
            }
            
            import json
            with open(backup_path, 'w', encoding='utf-8') as f:
                json.dump(backup_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Collection backed up to {backup_path}")
            return True
            
        except Exception as e:
            logger.error(f"Backup failed: {e}")
            return False


def create_rag_system(
    persist_directory: str = "./data/vector_db",
    collection_name: str = "medical_records"
) -> MedicalRAGSystem:
    """Factory function to create a RAG system."""
    return MedicalRAGSystem(
        persist_directory=persist_directory,
        collection_name=collection_name
    )