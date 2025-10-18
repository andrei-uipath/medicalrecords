"""
Medical data models for structured storage and querying.
Defines data structures for patients, visits, treatments, medications, etc.
"""

from datetime import datetime, date
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, field, asdict
from enum import Enum
import json
import uuid


class DocumentType(Enum):
    """Types of medical documents."""
    GENERAL = "general"
    VISIT_SUMMARY = "visit_summary"
    LAB_RESULTS = "lab_results"
    PRESCRIPTION = "prescription"
    IMAGING = "imaging"
    DISCHARGE_SUMMARY = "discharge_summary"
    VACCINATION_RECORD = "vaccination"
    ALLERGY_INFO = "allergy"
    SURGERY_REPORT = "surgery"
    SPECIALIST_REPORT = "specialist"


class Gender(Enum):
    """Gender options."""
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"
    UNKNOWN = "unknown"


class Severity(Enum):
    """Severity levels for conditions."""
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"


@dataclass
class Patient:
    """Patient information."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    date_of_birth: Optional[date] = None
    gender: Gender = Gender.UNKNOWN
    allergies: List[str] = field(default_factory=list)
    chronic_conditions: List[str] = field(default_factory=list)
    emergency_contact: Optional[str] = None
    insurance_info: Optional[str] = None
    primary_doctor: Optional[str] = None
    created_date: datetime = field(default_factory=datetime.now)
    last_updated: datetime = field(default_factory=datetime.now)
    
    def calculate_age(self, as_of_date: Optional[date] = None) -> Optional[int]:
        """Calculate patient age."""
        if not self.date_of_birth:
            return None
        
        if as_of_date is None:
            as_of_date = date.today()
        
        age = as_of_date.year - self.date_of_birth.year
        if as_of_date.month < self.date_of_birth.month or \
           (as_of_date.month == self.date_of_birth.month and as_of_date.day < self.date_of_birth.day):
            age -= 1
        
        return age
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary with proper serialization."""
        data = asdict(self)
        # Convert date objects to strings
        if self.date_of_birth:
            data['date_of_birth'] = self.date_of_birth.isoformat()
        data['created_date'] = self.created_date.isoformat()
        data['last_updated'] = self.last_updated.isoformat()
        data['gender'] = self.gender.value
        return data


@dataclass
class Medication:
    """Medication information."""
    name: str
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    route: Optional[str] = None  # oral, injection, topical, etc.
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    prescribing_doctor: Optional[str] = None
    indication: Optional[str] = None  # What it's for
    notes: Optional[str] = None
    
    def is_active(self, as_of_date: Optional[date] = None) -> bool:
        """Check if medication is currently active."""
        if as_of_date is None:
            as_of_date = date.today()
        
        if self.start_date and as_of_date < self.start_date:
            return False
        
        if self.end_date and as_of_date > self.end_date:
            return False
        
        return True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        if self.start_date:
            data['start_date'] = self.start_date.isoformat()
        if self.end_date:
            data['end_date'] = self.end_date.isoformat()
        return data


@dataclass
class Symptom:
    """Symptom information."""
    name: str
    severity: Optional[Severity] = None
    onset_date: Optional[date] = None
    duration: Optional[str] = None
    description: Optional[str] = None
    triggers: List[str] = field(default_factory=list)
    relieving_factors: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        if self.onset_date:
            data['onset_date'] = self.onset_date.isoformat()
        if self.severity:
            data['severity'] = self.severity.value
        return data


@dataclass
class Diagnosis:
    """Diagnosis information."""
    name: str
    icd_code: Optional[str] = None
    date_diagnosed: Optional[date] = None
    diagnosing_doctor: Optional[str] = None
    status: str = "active"  # active, resolved, chronic
    severity: Optional[Severity] = None
    notes: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        if self.date_diagnosed:
            data['date_diagnosed'] = self.date_diagnosed.isoformat()
        if self.severity:
            data['severity'] = self.severity.value
        return data


@dataclass
class Treatment:
    """Treatment information."""
    name: str
    type: str = "medication"  # medication, procedure, therapy, surgery
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    provider: Optional[str] = None
    facility: Optional[str] = None
    outcome: Optional[str] = None
    notes: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        if self.start_date:
            data['start_date'] = self.start_date.isoformat()
        if self.end_date:
            data['end_date'] = self.end_date.isoformat()
        return data


@dataclass
class VitalSigns:
    """Vital signs measurement."""
    date_measured: datetime
    temperature: Optional[float] = None  # Fahrenheit
    blood_pressure_systolic: Optional[int] = None
    blood_pressure_diastolic: Optional[int] = None
    heart_rate: Optional[int] = None  # BPM
    respiratory_rate: Optional[int] = None  # per minute
    oxygen_saturation: Optional[float] = None  # percentage
    weight: Optional[float] = None  # pounds
    height: Optional[float] = None  # inches
    bmi: Optional[float] = None
    notes: Optional[str] = None
    
    def calculate_bmi(self) -> Optional[float]:
        """Calculate BMI if height and weight are available."""
        if self.height and self.weight and self.height > 0:
            # BMI = weight(lbs) / height(inches)^2 * 703
            bmi = (self.weight / (self.height ** 2)) * 703
            self.bmi = round(bmi, 1)
            return self.bmi
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        data['date_measured'] = self.date_measured.isoformat()
        return data


@dataclass
class MedicalVisit:
    """Medical visit/appointment information."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str = ""
    visit_date: date = field(default_factory=date.today)
    visit_time: Optional[str] = None
    visit_type: str = "routine"  # routine, urgent, emergency, follow-up
    chief_complaint: Optional[str] = None
    provider: Optional[str] = None
    facility: Optional[str] = None
    department: Optional[str] = None
    
    # Medical information
    symptoms: List[Symptom] = field(default_factory=list)
    vital_signs: Optional[VitalSigns] = None
    diagnoses: List[Diagnosis] = field(default_factory=list)
    medications: List[Medication] = field(default_factory=list)
    treatments: List[Treatment] = field(default_factory=list)
    
    # Visit details
    duration_minutes: Optional[int] = None
    follow_up_needed: bool = False
    follow_up_date: Optional[date] = None
    follow_up_instructions: Optional[str] = None
    
    # Administrative
    insurance_claim: Optional[str] = None
    visit_cost: Optional[float] = None
    notes: Optional[str] = None
    created_date: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary with proper serialization."""
        data = asdict(self)
        
        # Convert dates
        data['visit_date'] = self.visit_date.isoformat()
        if self.follow_up_date:
            data['follow_up_date'] = self.follow_up_date.isoformat()
        data['created_date'] = self.created_date.isoformat()
        
        # Convert nested objects
        data['symptoms'] = [symptom.to_dict() for symptom in self.symptoms]
        data['diagnoses'] = [diagnosis.to_dict() for diagnosis in self.diagnoses]
        data['medications'] = [medication.to_dict() for medication in self.medications]
        data['treatments'] = [treatment.to_dict() for treatment in self.treatments]
        
        if self.vital_signs:
            data['vital_signs'] = self.vital_signs.to_dict()
        
        return data


@dataclass
class MedicalDocument:
    """Medical document metadata and content."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    patient_id: str = ""
    filename: str = ""
    document_type: DocumentType = DocumentType.GENERAL
    document_date: Optional[date] = None
    provider: Optional[str] = None
    facility: Optional[str] = None
    
    # Content
    raw_content: str = ""
    processed_content: Optional[str] = None
    
    # Extracted information
    visit_id: Optional[str] = None  # Link to associated visit
    extracted_info: Dict[str, Any] = field(default_factory=dict)
    
    # Metadata
    file_path: Optional[str] = None
    file_size: Optional[int] = None
    file_hash: Optional[str] = None
    processing_date: datetime = field(default_factory=datetime.now)
    created_date: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = asdict(self)
        
        # Convert dates
        if self.document_date:
            data['document_date'] = self.document_date.isoformat()
        data['processing_date'] = self.processing_date.isoformat()
        data['created_date'] = self.created_date.isoformat()
        
        # Convert enum
        data['document_type'] = self.document_type.value
        
        return data


class MedicalQuery:
    """Helper class for medical queries and information retrieval."""
    
    @staticmethod
    def find_flu_episodes(visits: List[MedicalVisit], patient_id: str) -> List[MedicalVisit]:
        """Find flu episodes for a patient."""
        flu_visits = []
        
        for visit in visits:
            if visit.patient_id != patient_id:
                continue
            
            # Check diagnoses for flu-related terms
            flu_terms = ['flu', 'influenza', 'viral syndrome', 'upper respiratory infection']
            
            for diagnosis in visit.diagnoses:
                if any(term in diagnosis.name.lower() for term in flu_terms):
                    flu_visits.append(visit)
                    break
            
            # Check symptoms for flu-like symptoms
            if not any(v.id == visit.id for v in flu_visits):
                flu_symptoms = ['fever', 'cough', 'body aches', 'fatigue', 'headache']
                visit_symptoms = [s.name.lower() for s in visit.symptoms]
                
                if len(set(flu_symptoms) & set(visit_symptoms)) >= 2:
                    flu_visits.append(visit)
        
        # Sort by date (most recent first)
        flu_visits.sort(key=lambda v: v.visit_date, reverse=True)
        return flu_visits
    
    @staticmethod
    def get_current_medications(visits: List[MedicalVisit], patient_id: str, as_of_date: Optional[date] = None) -> List[Medication]:
        """Get current medications for a patient."""
        if as_of_date is None:
            as_of_date = date.today()
        
        current_meds = []
        
        for visit in visits:
            if visit.patient_id != patient_id:
                continue
            
            for medication in visit.medications:
                if medication.is_active(as_of_date):
                    # Check if we already have this medication
                    existing = next((m for m in current_meds if m.name.lower() == medication.name.lower()), None)
                    if not existing:
                        current_meds.append(medication)
                    elif medication.start_date and (not existing.start_date or medication.start_date > existing.start_date):
                        # Replace with more recent prescription
                        current_meds.remove(existing)
                        current_meds.append(medication)
        
        return current_meds
    
    @staticmethod
    def get_chronic_conditions(visits: List[MedicalVisit], patient_id: str) -> List[str]:
        """Get chronic conditions for a patient."""
        chronic_terms = ['chronic', 'diabetes', 'hypertension', 'asthma', 'allergy', 'allergic']
        chronic_conditions = set()
        
        for visit in visits:
            if visit.patient_id != patient_id:
                continue
            
            for diagnosis in visit.diagnoses:
                diagnosis_lower = diagnosis.name.lower()
                if any(term in diagnosis_lower for term in chronic_terms) or diagnosis.status == 'chronic':
                    chronic_conditions.add(diagnosis.name)
        
        return list(chronic_conditions)
    
    @staticmethod
    def get_visit_history_by_date_range(
        visits: List[MedicalVisit], 
        patient_id: str, 
        start_date: date, 
        end_date: date
    ) -> List[MedicalVisit]:
        """Get visits within a date range."""
        filtered_visits = []
        
        for visit in visits:
            if visit.patient_id == patient_id and start_date <= visit.visit_date <= end_date:
                filtered_visits.append(visit)
        
        # Sort by date
        filtered_visits.sort(key=lambda v: v.visit_date)
        return filtered_visits


def create_patient(name: str, date_of_birth: Optional[date] = None, gender: Gender = Gender.UNKNOWN) -> Patient:
    """Factory function to create a patient."""
    return Patient(
        name=name,
        date_of_birth=date_of_birth,
        gender=gender
    )


def create_medical_visit(patient_id: str, visit_date: date, provider: Optional[str] = None) -> MedicalVisit:
    """Factory function to create a medical visit."""
    return MedicalVisit(
        patient_id=patient_id,
        visit_date=visit_date,
        provider=provider
    )