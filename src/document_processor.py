"""
Document processing module for medical records.
Handles PDF, DOCX, and TXT files with medical-specific parsing.
"""

import os
import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from dataclasses import dataclass

# Document processing imports
import PyPDF2
import pdfplumber
from docx import Document
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


@dataclass
class ExtractedMedicalInfo:
    """Structured medical information extracted from documents."""
    patient_name: Optional[str] = None
    date_of_service: Optional[str] = None
    age: Optional[str] = None
    symptoms: List[str] = None
    diagnoses: List[str] = None
    medications: List[str] = None
    treatments: List[str] = None
    doctor_name: Optional[str] = None
    facility: Optional[str] = None
    raw_text: str = ""
    
    def __post_init__(self):
        if self.symptoms is None:
            self.symptoms = []
        if self.diagnoses is None:
            self.diagnoses = []
        if self.medications is None:
            self.medications = []
        if self.treatments is None:
            self.treatments = []


class MedicalDocumentProcessor:
    """
    Processes medical documents and extracts structured information.
    Supports PDF, DOCX, and TXT formats.
    """
    
    def __init__(self):
        self.supported_formats = ['.pdf', '.docx', '.txt']
        self._setup_medical_patterns()
    
    def _setup_medical_patterns(self):
        """Setup regex patterns for extracting medical information."""
        
        # Date patterns
        self.date_patterns = [
            r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b',  # MM/DD/YYYY or MM-DD-YYYY
            r'\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b',  # YYYY/MM/DD or YYYY-MM-DD
            r'\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b',
            r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(\d{4})\b'
        ]
        
        # Age patterns
        self.age_patterns = [
            r'\b(\d{1,2})\s*(?:year|yr)s?\s*old\b',
            r'\bage\s*:?\s*(\d{1,2})\b',
            r'\b(\d{1,2})\s*y\.?o\.?\b'
        ]
        
        # Common medical terms and patterns
        self.symptom_keywords = [
            'fever', 'cough', 'headache', 'nausea', 'vomiting', 'diarrhea', 'constipation',
            'fatigue', 'weakness', 'dizziness', 'pain', 'ache', 'swelling', 'rash',
            'shortness of breath', 'difficulty breathing', 'chest pain', 'abdominal pain',
            'sore throat', 'runny nose', 'congestion', 'sneezing', 'itching'
        ]
        
        self.diagnosis_patterns = [
            r'diagnosis\s*:?\s*([^\n]+)',
            r'impression\s*:?\s*([^\n]+)',
            r'assessment\s*:?\s*([^\n]+)',
            r'dx\s*:?\s*([^\n]+)'
        ]
        
        self.medication_patterns = [
            r'(?:prescribed|medication|rx|drug)\s*:?\s*([^\n]+)',
            r'(?:take|taking|given)\s+([a-zA-Z]+(?:\s+\d+\s*mg)?)',
            r'\b([a-zA-Z]+)\s+\d+\s*mg\b',
            r'\b([a-zA-Z]+)\s+\d+\s*ml\b'
        ]
        
        self.treatment_patterns = [
            r'treatment\s*:?\s*([^\n]+)',
            r'therapy\s*:?\s*([^\n]+)',
            r'procedure\s*:?\s*([^\n]+)',
            r'intervention\s*:?\s*([^\n]+)'
        ]
    
    def is_supported_format(self, file_path: str) -> bool:
        """Check if file format is supported."""
        return Path(file_path).suffix.lower() in self.supported_formats
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file using multiple methods."""
        text = ""
        
        try:
            # Try pdfplumber first (better for complex layouts)
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            logger.warning(f"pdfplumber failed for {file_path}: {e}")
            
            # Fallback to PyPDF2
            try:
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
            except Exception as e2:
                logger.error(f"PyPDF2 also failed for {file_path}: {e2}")
                raise
        
        return text.strip()
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file."""
        try:
            doc = Document(file_path)
            text = ""
            
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + " "
                    text += "\n"
            
            return text.strip()
            
        except Exception as e:
            logger.error(f"Failed to extract text from DOCX {file_path}: {e}")
            raise
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read().strip()
        except UnicodeDecodeError:
            # Try with different encodings
            for encoding in ['latin-1', 'cp1252', 'iso-8859-1']:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        return file.read().strip()
                except UnicodeDecodeError:
                    continue
            raise Exception(f"Could not decode text file {file_path}")
    
    def extract_text(self, file_path: str) -> str:
        """Extract text from any supported document format."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not self.is_supported_format(file_path):
            raise ValueError(f"Unsupported file format: {file_path}")
        
        file_ext = Path(file_path).suffix.lower()
        
        logger.info(f"Extracting text from {file_path}")
        
        if file_ext == '.pdf':
            return self.extract_text_from_pdf(file_path)
        elif file_ext == '.docx':
            return self.extract_text_from_docx(file_path)
        elif file_ext == '.txt':
            return self.extract_text_from_txt(file_path)
        else:
            raise ValueError(f"Unsupported format: {file_ext}")
    
    def extract_dates(self, text: str) -> List[str]:
        """Extract dates from text using various patterns."""
        dates = []
        
        for pattern in self.date_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                dates.append(match.group().strip())
        
        # Remove duplicates while preserving order
        seen = set()
        unique_dates = []
        for date in dates:
            if date not in seen:
                seen.add(date)
                unique_dates.append(date)
        
        return unique_dates
    
    def extract_ages(self, text: str) -> List[str]:
        """Extract age mentions from text."""
        ages = []
        
        for pattern in self.age_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                # Extract the numeric part
                age_num = re.search(r'\d+', match.group())
                if age_num:
                    ages.append(age_num.group())
        
        return list(set(ages))  # Remove duplicates
    
    def extract_patient_names(self, text: str) -> List[str]:
        """Extract potential patient names from text."""
        names = []
        
        # Look for common patterns like "Patient: John Doe" or "Name: Jane Smith"
        name_patterns = [
            r'(?:patient|name|client)\s*:?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'\b([A-Z][a-z]+\s+[A-Z][a-z]+)\s+(?:DOB|born|age)',
            r'Dear\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
        ]
        
        for pattern in name_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                name = match.group(1).strip()
                if len(name.split()) >= 2:  # At least first and last name
                    names.append(name)
        
        return list(set(names))
    
    def extract_symptoms(self, text: str) -> List[str]:
        """Extract symptoms from text."""
        symptoms = []
        text_lower = text.lower()
        
        # Look for symptom keywords
        for symptom in self.symptom_keywords:
            if symptom in text_lower:
                symptoms.append(symptom)
        
        # Look for patterns like "complains of X" or "presents with Y"
        symptom_patterns = [
            r'(?:complains? of|presents with|reports?)\s+([^\.\n]+)',
            r'(?:symptoms?|chief complaint)\s*:?\s*([^\.\n]+)',
            r'(?:experiencing|suffering from)\s+([^\.\n]+)'
        ]
        
        for pattern in symptom_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                symptom_text = match.group(1).strip()
                symptoms.append(symptom_text)
        
        return symptoms
    
    def extract_diagnoses(self, text: str) -> List[str]:
        """Extract diagnoses from text."""
        diagnoses = []
        
        for pattern in self.diagnosis_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                diagnosis = match.group(1).strip()
                diagnoses.append(diagnosis)
        
        return diagnoses
    
    def extract_medications(self, text: str) -> List[str]:
        """Extract medications from text."""
        medications = []
        
        for pattern in self.medication_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                medication = match.group(1).strip()
                medications.append(medication)
        
        return medications
    
    def extract_treatments(self, text: str) -> List[str]:
        """Extract treatments from text."""
        treatments = []
        
        for pattern in self.treatment_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                treatment = match.group(1).strip()
                treatments.append(treatment)
        
        return treatments
    
    def extract_medical_info(self, text: str) -> ExtractedMedicalInfo:
        """Extract all medical information from text."""
        logger.info("Extracting medical information from text")
        
        extracted = ExtractedMedicalInfo(raw_text=text)
        
        # Extract various components
        dates = self.extract_dates(text)
        extracted.date_of_service = dates[0] if dates else None
        
        ages = self.extract_ages(text)
        extracted.age = ages[0] if ages else None
        
        names = self.extract_patient_names(text)
        extracted.patient_name = names[0] if names else None
        
        extracted.symptoms = self.extract_symptoms(text)
        extracted.diagnoses = self.extract_diagnoses(text)
        extracted.medications = self.extract_medications(text)
        extracted.treatments = self.extract_treatments(text)
        
        # Look for doctor/provider names
        doctor_patterns = [
            r'(?:dr\.?|doctor|physician|provider)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'([A-Z][a-z]+\s+[A-Z][a-z]+),?\s+M\.?D\.?'
        ]
        
        for pattern in doctor_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                extracted.doctor_name = match.group(1).strip()
                break
        
        # Look for facility/clinic names
        facility_patterns = [
            r'([A-Z][a-zA-Z\s]+(?:clinic|hospital|medical center|health center))',
            r'([A-Z][a-zA-Z\s]+)\s*medical\s*group'
        ]
        
        for pattern in facility_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                extracted.facility = match.group(1).strip()
                break
        
        return extracted
    
    def process_document(
        self, 
        file_path: str, 
        patient_name: Optional[str] = None
    ) -> Tuple[str, ExtractedMedicalInfo]:
        """
        Process a medical document and extract text and structured information.
        
        Args:
            file_path: Path to the document file
            patient_name: Optional patient name (overrides extracted name)
            
        Returns:
            Tuple of (extracted_text, medical_info)
        """
        logger.info(f"Processing medical document: {file_path}")
        
        # Extract text content
        text = self.extract_text(file_path)
        
        if not text.strip():
            raise ValueError(f"No text content extracted from {file_path}")
        
        # Extract medical information
        medical_info = self.extract_medical_info(text)
        
        # Override patient name if provided
        if patient_name:
            medical_info.patient_name = patient_name
        
        logger.info(f"Successfully processed document: {len(text)} characters extracted")
        
        return text, medical_info
    
    def get_document_metadata(self, file_path: str, medical_info: ExtractedMedicalInfo) -> Dict[str, Any]:
        """Generate metadata for a processed document."""
        file_stats = os.stat(file_path)
        
        metadata = {
            "filename": os.path.basename(file_path),
            "file_size": file_stats.st_size,
            "file_modified": datetime.fromtimestamp(file_stats.st_mtime).isoformat(),
            "processing_date": datetime.now().isoformat(),
            "patient_name": medical_info.patient_name,
            "date_of_service": medical_info.date_of_service,
            "age": medical_info.age,
            "doctor_name": medical_info.doctor_name,
            "facility": medical_info.facility,
            "symptoms_count": len(medical_info.symptoms),
            "diagnoses_count": len(medical_info.diagnoses),
            "medications_count": len(medical_info.medications),
            "treatments_count": len(medical_info.treatments),
            "content_length": len(medical_info.raw_text)
        }
        
        return metadata


def create_document_processor() -> MedicalDocumentProcessor:
    """Factory function to create a document processor."""
    return MedicalDocumentProcessor()