from enum import Enum
from pydantic import BaseModel
from typing import Optional, Dict, Any
from datetime import date

class DocumentTypeEnum(str, Enum):
    """Document type enumeration"""
    PAN = "PAN"
    AADHAAR = "AADHAAR"
    OFFER_LETTER = "OFFER_LETTER"
    UNKNOWN = "UNKNOWN"

class PANDetails(BaseModel):
    """PAN card details schema"""
    pan_no: Optional[str] = None
    name: Optional[str] = None
    father_name: Optional[str] = None
    dob: Optional[str] = None
    pan_validation: Optional[bool] = None

class AadhaarDetails(BaseModel):
    """Aadhaar card details schema"""
    aadhaar_no: Optional[str] = None
    name: Optional[str] = None
    dob: Optional[str] = None
    gender: Optional[str] = None
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    pincode: Optional[str] = None

class OfferLetterDetails(BaseModel):
    """Offer letter details schema"""
    designation: Optional[str] = None
    reporting_manager: Optional[str] = None
    start_date: Optional[str] = None

class DocumentProcessingResponse(BaseModel):
    """Document processing response schema"""
    filename: str
    file_path: Optional[str] = None
    document_type: DocumentTypeEnum
    details: Dict[str, Any]
    raw_text: str
    status: str

class DocumentUploadRequest(BaseModel):
    """Document upload request schema"""
    file: bytes
    filename: str

class ErrorResponse(BaseModel):
    """Error response schema"""
    error: str
    detail: str
    status_code: int