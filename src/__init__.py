"""
Medical Records RAG System Package Initialization
"""

__version__ = "1.0.0"
__author__ = "Medical RAG System"
__description__ = "Offline AI-powered medical records management system"

# Import main components for easier access
from .ollama_client import OllamaClient, OllamaConfig, create_ollama_client
from .rag_system import MedicalRAGSystem, create_rag_system
from .document_processor import MedicalDocumentProcessor, create_document_processor
from .query_interface import MedicalQueryInterface, create_medical_query_interface
from .medical_models import Patient, MedicalVisit, Medication, Diagnosis, Symptom

__all__ = [
    "OllamaClient",
    "OllamaConfig", 
    "create_ollama_client",
    "MedicalRAGSystem",
    "create_rag_system",
    "MedicalDocumentProcessor",
    "create_document_processor",
    "MedicalQueryInterface",
    "create_medical_query_interface",
    "Patient",
    "MedicalVisit",
    "Medication",
    "Diagnosis",
    "Symptom"
]