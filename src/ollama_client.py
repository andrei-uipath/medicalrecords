"""
Ollama integration module for offline medical records AI processing.
Provides a secure, local-only interface to Ollama models.
"""

import requests
import json
import logging
import time
from typing import Dict, List, Optional, Union
from dataclasses import dataclass
from requests.exceptions import ConnectionError, RequestException

logger = logging.getLogger(__name__)


@dataclass
class OllamaConfig:
    """Configuration for Ollama connection."""
    base_url: str = "http://localhost:11434"
    model: str = "llama2"
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout: int = 60


class OllamaClient:
    """
    Client for interacting with Ollama API for medical record processing.
    Ensures all processing remains local and private.
    """
    
    def __init__(self, config: OllamaConfig):
        self.config = config
        self.session = requests.Session()
        self.session.timeout = config.timeout
        
    def is_available(self) -> bool:
        """Check if Ollama service is running and accessible."""
        try:
            response = self.session.get(f"{self.config.base_url}/api/tags")
            return response.status_code == 200
        except (ConnectionError, RequestException) as e:
            logger.error(f"Ollama service not available: {e}")
            return False
    
    def list_models(self) -> List[str]:
        """Get list of available models."""
        try:
            response = self.session.get(f"{self.config.base_url}/api/tags")
            if response.status_code == 200:
                data = response.json()
                return [model["name"] for model in data.get("models", [])]
            return []
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []
    
    def pull_model(self, model_name: str) -> bool:
        """Pull a model if not already available."""
        try:
            response = self.session.post(
                f"{self.config.base_url}/api/pull",
                json={"name": model_name},
                stream=True
            )
            
            if response.status_code == 200:
                logger.info(f"Successfully pulled model: {model_name}")
                return True
            else:
                logger.error(f"Failed to pull model {model_name}: {response.status_code}")
                return False
                
        except Exception as e:
            logger.error(f"Error pulling model {model_name}: {e}")
            return False
    
    def generate(
        self, 
        prompt: str, 
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None
    ) -> Optional[str]:
        """
        Generate text using Ollama model.
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt for context
            model: Model to use (defaults to config model)
            temperature: Temperature for generation
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text or None if failed
        """
        try:
            payload = {
                "model": model or self.config.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature or self.config.temperature,
                    "num_predict": max_tokens or self.config.max_tokens
                }
            }
            
            if system_prompt:
                payload["system"] = system_prompt
            
            response = self.session.post(
                f"{self.config.base_url}/api/generate",
                json=payload
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
            else:
                logger.error(f"Generation failed: {response.status_code} - {response.text}")
                return None
                
        except Exception as e:
            logger.error(f"Error during generation: {e}")
            return None
    
    def chat(
        self, 
        messages: List[Dict[str, str]], 
        model: Optional[str] = None
    ) -> Optional[str]:
        """
        Chat completion using Ollama.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            model: Model to use
            
        Returns:
            Assistant response or None if failed
        """
        try:
            payload = {
                "model": model or self.config.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens
                }
            }
            
            response = self.session.post(
                f"{self.config.base_url}/api/chat",
                json=payload
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("message", {}).get("content", "").strip()
            else:
                logger.error(f"Chat failed: {response.status_code} - {response.text}")
                return None
                
        except Exception as e:
            logger.error(f"Error during chat: {e}")
            return None
    
    def extract_medical_info(self, text: str) -> Dict[str, any]:
        """
        Extract structured medical information from text using AI.
        
        Args:
            text: Medical document text
            
        Returns:
            Dictionary with extracted medical information
        """
        system_prompt = """You are a medical information extraction specialist. 
        Extract structured information from medical documents. 
        Return information in JSON format with the following fields:
        - patient_name: string
        - date_of_visit: string (YYYY-MM-DD format)
        - age_at_visit: string
        - chief_complaint: string
        - symptoms: list of strings
        - diagnoses: list of strings
        - medications: list of strings with dosage
        - treatments: list of strings
        - follow_up: string
        - notes: string
        
        Only extract information that is explicitly stated in the document.
        Use "unknown" or empty list/string for missing information."""
        
        prompt = f"Extract medical information from this document:\n\n{text[:3000]}"
        
        response = self.generate(prompt, system_prompt)
        
        if response:
            try:
                # Try to parse JSON response
                import re
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
            except json.JSONDecodeError:
                logger.warning("Failed to parse AI response as JSON")
        
        # Return empty structure if extraction fails
        return {
            "patient_name": "unknown",
            "date_of_visit": "unknown",
            "age_at_visit": "unknown",
            "chief_complaint": "unknown",
            "symptoms": [],
            "diagnoses": [],
            "medications": [],
            "treatments": [],
            "follow_up": "unknown",
            "notes": response or "extraction_failed"
        }
    
    def answer_medical_query(
        self, 
        query: str, 
        context_documents: List[str],
        patient_name: Optional[str] = None
    ) -> str:
        """
        Answer medical queries using retrieved context documents.
        
        Args:
            query: User's medical question
            context_documents: Relevant document excerpts
            patient_name: Optional patient name for context
            
        Returns:
            AI-generated answer based on the medical records
        """
        # Prepare context
        context = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(context_documents)])
        
        system_prompt = """You are a medical records assistant. Answer questions based ONLY on the provided medical records context. 
        
        Important guidelines:
        - Only use information explicitly found in the provided documents
        - If information is not in the documents, clearly state "I don't have this information in the available records"
        - Always cite which document(s) your answer comes from
        - For dates, be as specific as possible
        - For treatments and medications, include dosages and duration when available
        - If asking about "last time" something happened, find the most recent occurrence
        - Be precise about patient names and ages
        
        Do not make medical recommendations or provide medical advice."""
        
        prompt = f"""Question: {query}
        
        Patient Context: {patient_name or "Family medical records"}
        
        Available Medical Records:
        {context}
        
        Please answer the question based on the medical records provided above."""
        
        response = self.generate(prompt, system_prompt)
        return response or "I'm unable to process your query at this time. Please check if Ollama is running."


def create_ollama_client(config: Optional[OllamaConfig] = None) -> OllamaClient:
    """Factory function to create an Ollama client."""
    if config is None:
        config = OllamaConfig()
    return OllamaClient(config)


def check_ollama_setup() -> Dict[str, any]:
    """
    Check if Ollama is properly set up and return status information.
    
    Returns:
        Dictionary with setup status and recommendations
    """
    client = create_ollama_client()
    
    status = {
        "ollama_running": False,
        "models_available": [],
        "recommended_models": ["llama2", "mistral", "codellama"],
        "setup_complete": False,
        "messages": []
    }
    
    # Check if Ollama is running
    if client.is_available():
        status["ollama_running"] = True
        status["messages"].append("✓ Ollama service is running")
        
        # Check available models
        models = client.list_models()
        status["models_available"] = models
        
        if models:
            status["messages"].append(f"✓ Found {len(models)} model(s): {', '.join(models)}")
            status["setup_complete"] = True
        else:
            status["messages"].append("⚠ No models found. Please install a model first.")
            status["messages"].append("Run: ollama pull llama2")
    else:
        status["messages"].append("✗ Ollama service not running")
        status["messages"].append("Please install and start Ollama from https://ollama.ai/")
    
    return status