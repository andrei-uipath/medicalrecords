"""
Medical query interface that combines RAG retrieval with Ollama AI processing.
Provides natural language querying of medical records.
"""

import logging
import yaml
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime, date
import os

from ollama_client import OllamaClient, OllamaConfig, create_ollama_client
from rag_system import MedicalRAGSystem, create_rag_system
from document_processor import MedicalDocumentProcessor, create_document_processor
from medical_models import Patient, MedicalVisit, MedicalQuery

logger = logging.getLogger(__name__)


class MedicalQueryInterface:
    """
    Main interface for querying medical records using RAG + Ollama.
    Combines document retrieval with AI-powered natural language processing.
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        ollama_config: Optional[OllamaConfig] = None,
        rag_persist_dir: Optional[str] = None
    ):
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize components
        self.ollama_client = self._initialize_ollama(ollama_config)
        self.rag_system = self._initialize_rag(rag_persist_dir)
        self.doc_processor = create_document_processor()
        
        # System prompts for different query types
        self._setup_system_prompts()
    
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = "./config/config.yaml"
        
        if not os.path.exists(config_path):
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return self._get_default_config()
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'ollama': {
                'base_url': 'http://localhost:11434',
                'model': 'llama2',
                'temperature': 0.1,
                'max_tokens': 2048
            },
            'vector_db': {
                'persist_directory': './data/vector_db',
                'collection_name': 'medical_records',
                'chunk_size': 1000,
                'chunk_overlap': 200
            },
            'medical': {
                'extract_dates': True,
                'extract_medications': True,
                'extract_diagnoses': True,
                'extract_symptoms': True
            }
        }
    
    def _initialize_ollama(self, config: Optional[OllamaConfig]) -> OllamaClient:
        """Initialize Ollama client."""
        if config is None:
            ollama_config = OllamaConfig(
                base_url=self.config['ollama']['base_url'],
                model=self.config['ollama']['model'],
                temperature=self.config['ollama']['temperature'],
                max_tokens=self.config['ollama']['max_tokens']
            )
        else:
            ollama_config = config
        
        client = create_ollama_client(ollama_config)
        
        if not client.is_available():
            logger.error("Ollama service is not available. Please start Ollama first.")
            raise ConnectionError("Ollama service not available")
        
        logger.info("Ollama client initialized successfully")
        return client
    
    def _initialize_rag(self, persist_dir: Optional[str]) -> MedicalRAGSystem:
        """Initialize RAG system."""
        if persist_dir is None:
            persist_dir = self.config['vector_db']['persist_directory']
        
        rag_system = create_rag_system(
            persist_directory=persist_dir,
            collection_name=self.config['vector_db']['collection_name']
        )
        
        logger.info("RAG system initialized successfully")
        return rag_system
    
    def _setup_system_prompts(self):
        """Setup system prompts for different types of queries."""
        
        self.medical_qa_prompt = """You are a medical records assistant for a family. You help answer questions about medical history based on the provided medical records.

IMPORTANT GUIDELINES:
- Answer questions using ONLY the information provided in the medical records
- If information is not available in the records, clearly state "I don't have this information in the available records"
- Be specific about dates, ages, treatments, and outcomes when available
- For questions about "last time" something happened, find the most recent occurrence
- Include relevant details like medications, dosages, treatments, and follow-up instructions
- Always cite which record or visit your information comes from
- Do not provide medical advice or recommendations
- Be precise and factual

When answering:
1. Directly answer the question first
2. Provide supporting details from the records
3. Mention the date and context of the information
4. If multiple occurrences exist, focus on the most recent unless asked otherwise"""

        self.symptom_tracking_prompt = """You are helping track symptoms and medical conditions for a family. Based on the medical records provided, identify patterns, timelines, and relevant medical information.

Focus on:
- Timeline of symptoms and conditions
- Frequency of occurrences
- Treatments and their effectiveness
- Age at time of diagnosis or symptoms
- Any patterns or triggers mentioned
- Follow-up care and outcomes

Be specific about dates and provide context for each occurrence."""

        self.medication_tracking_prompt = """You are helping track medications and treatments for a family. Based on the medical records, provide information about:

- Current and past medications
- Dosages and frequency
- Duration of treatment
- Prescribing doctors
- Effectiveness and side effects mentioned
- Changes in medications over time

Be specific about dates, dosages, and context."""
    
    def add_document(
        self,
        file_path: str,
        patient_name: str,
        document_type: str = "general"
    ) -> bool:
        """
        Add a medical document to the system.
        
        Args:
            file_path: Path to the document file
            patient_name: Name of the patient
            document_type: Type of medical document
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Adding document: {file_path} for patient: {patient_name}")
            
            # Process the document
            text_content, medical_info = self.doc_processor.process_document(
                file_path, patient_name
            )
            
            # Generate metadata
            metadata = self.doc_processor.get_document_metadata(file_path, medical_info)
            
            # Add medical information, converting lists to strings and handling None values
            additional_metadata = {
                'document_type': document_type,
                'patient_name': patient_name,
                # Convert lists to strings for ChromaDB compatibility
                'symptoms': ', '.join(medical_info.symptoms) if medical_info.symptoms else '',
                'diagnoses': ', '.join(medical_info.diagnoses) if medical_info.diagnoses else '',
                'medications': ', '.join(medical_info.medications) if medical_info.medications else '',
                'treatments': ', '.join(medical_info.treatments) if medical_info.treatments else ''
            }
            
            # Merge and clean metadata (convert None values to empty strings)
            metadata.update(additional_metadata)
            cleaned_metadata = {}
            for key, value in metadata.items():
                if value is None:
                    cleaned_metadata[key] = ''
                elif isinstance(value, (list, dict)):
                    cleaned_metadata[key] = str(value)  # Convert complex types to strings
                else:
                    cleaned_metadata[key] = value
            
            # Add to RAG system
            doc_id = self.rag_system.add_document(
                content=text_content,
                filename=os.path.basename(file_path),
                patient_name=patient_name,
                document_type=document_type,
                metadata=cleaned_metadata
            )
            
            logger.info(f"Successfully added document with ID: {doc_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add document {file_path}: {e}")
            return False
    
    def query(
        self,
        question: str,
        patient_name: Optional[str] = None,
        n_results: int = 5,
        min_similarity: float = 0.1
    ) -> str:
        """
        Query medical records using natural language.
        
        Args:
            question: Natural language question
            patient_name: Optional patient name to filter results
            n_results: Maximum number of results to retrieve
            min_similarity: Minimum similarity threshold
            
        Returns:
            AI-generated answer based on medical records
        """
        try:
            logger.info(f"Processing query: {question[:100]}...")
            
            # Search for relevant documents
            search_results = self.rag_system.search_documents(
                query=question,
                patient_name=patient_name,
                n_results=n_results,
                min_similarity=min_similarity
            )
            
            if not search_results:
                return "I couldn't find any relevant medical records for your question. Please check if the information exists in the uploaded documents."
            
            # Prepare context from search results
            context_documents = []
            for result in search_results:
                metadata = result['metadata']
                content = result['content']
                
                # Create a structured context entry
                context_entry = f"""
Record from {metadata.get('filename', 'Unknown file')} 
Patient: {metadata.get('patient_name', 'Unknown')}
Date: {metadata.get('date_of_service', 'Unknown date')}
Document type: {metadata.get('document_type', 'general')}

Content:
{content}
"""
                context_documents.append(context_entry)
            
            # Determine the type of query to use appropriate prompt
            question_lower = question.lower()
            if any(term in question_lower for term in ['medication', 'prescription', 'drug', 'dose']):
                system_prompt = self.medication_tracking_prompt
            elif any(term in question_lower for term in ['symptom', 'pain', 'fever', 'sick', 'illness']):
                system_prompt = self.symptom_tracking_prompt
            else:
                system_prompt = self.medical_qa_prompt
            
            # Generate answer using Ollama
            answer = self.ollama_client.answer_medical_query(
                query=question,
                context_documents=context_documents,
                patient_name=patient_name
            )
            
            # Add metadata about the search
            metadata_info = f"\n\n[Based on {len(search_results)} relevant record(s)]"
            
            return answer + metadata_info
            
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return f"I encountered an error while processing your question: {str(e)}"
    
    def get_patient_summary(self, patient_name: str) -> Dict[str, Any]:
        """Get a comprehensive summary for a patient."""
        try:
            documents = self.rag_system.get_patient_documents(patient_name)
            
            if not documents:
                return {"error": f"No records found for patient: {patient_name}"}
            
            # Generate AI summary
            all_content = ""
            for doc in documents:
                for chunk in doc["chunks"]:
                    all_content += chunk["content"] + "\n\n"
            
            summary_prompt = f"""Provide a comprehensive medical summary for {patient_name} based on all available records. Include:

1. Overview of medical history
2. Chronic conditions and ongoing health issues
3. Recent visits and treatments
4. Current medications (if any)
5. Important medical events by timeline
6. Any allergies or special considerations

Medical Records:
{all_content[:4000]}"""  # Limit content to avoid token limits
            
            summary = self.ollama_client.generate(
                prompt=summary_prompt,
                system_prompt="You are creating a medical summary. Be factual, organized, and comprehensive."
            )
            
            return {
                "patient_name": patient_name,
                "total_documents": len(documents),
                "summary": summary,
                "documents": [
                    {
                        "filename": doc["filename"],
                        "document_type": doc["document_type"],
                        "date_added": doc["date_added"]
                    } for doc in documents
                ]
            }
            
        except Exception as e:
            logger.error(f"Failed to generate patient summary: {e}")
            return {"error": str(e)}
    
    def search_by_condition(self, condition: str, patient_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search for records related to a specific medical condition."""
        return self.rag_system.search_documents(
            query=condition,
            patient_name=patient_name,
            n_results=10
        )
    
    def get_timeline(self, patient_name: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
        """Get a timeline of medical events for a patient."""
        try:
            documents = self.rag_system.get_patient_documents(patient_name)
            
            if not documents:
                return f"No records found for patient: {patient_name}"
            
            # Collect all content with dates
            timeline_content = ""
            for doc in documents:
                timeline_content += f"Document: {doc['filename']} (Added: {doc['date_added']})\n"
                for chunk in doc["chunks"]:
                    timeline_content += chunk["content"] + "\n\n"
            
            timeline_prompt = f"""Create a chronological timeline of medical events for {patient_name}. 
            
            Extract dates and events from the records and organize them chronologically. Include:
            - Visit dates
            - Diagnoses
            - Treatments started or stopped
            - Medication changes
            - Significant symptoms or events
            
            Format as a timeline with dates and brief descriptions.
            
            Medical Records:
            {timeline_content[:4000]}"""
            
            timeline = self.ollama_client.generate(
                prompt=timeline_prompt,
                system_prompt="Create a chronological medical timeline. Be factual and focus on dates and key medical events."
            )
            
            return timeline
            
        except Exception as e:
            logger.error(f"Failed to generate timeline: {e}")
            return f"Error generating timeline: {str(e)}"
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get status of all system components."""
        status = {
            "ollama": {
                "available": self.ollama_client.is_available(),
                "models": self.ollama_client.list_models(),
                "config": {
                    "base_url": self.ollama_client.config.base_url,
                    "model": self.ollama_client.config.model
                }
            },
            "rag_system": self.rag_system.get_collection_stats(),
            "timestamp": datetime.now().isoformat()
        }
        
        return status
    
    def backup_data(self, backup_path: str) -> bool:
        """Create a backup of all medical data."""
        try:
            return self.rag_system.backup_collection(backup_path)
        except Exception as e:
            logger.error(f"Backup failed: {e}")
            return False


def create_medical_query_interface(
    config_path: Optional[str] = None,
    ollama_config: Optional[OllamaConfig] = None,
    rag_persist_dir: Optional[str] = None
) -> MedicalQueryInterface:
    """Factory function to create a medical query interface."""
    return MedicalQueryInterface(
        config_path=config_path,
        ollama_config=ollama_config,
        rag_persist_dir=rag_persist_dir
    )