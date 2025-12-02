import cv2
import numpy as np
import re
# import fitz  # Commented out to avoid dependency issues 
from pathlib import Path
from paddleocr import PaddleOCR
import pytesseract
from datetime import datetime

# Configure for macOS
pytesseract.pytesseract.tesseract_cmd = '/usr/local/bin/tesseract'

# Initialize OCR
ocr = PaddleOCR(use_textline_orientation=True, lang='en')

class DocumentProcessor:
    def __init__(self):
        self.results = []
        print("🔧 OCR Processor Initialized for macOS")
        
    def process_image(self, image_path):
        """Process single image file"""
        print(f"\n📷 Processing: {Path(image_path).name}")
        
        try:
            # Read and preprocess image
            img = cv2.imread(image_path)
            if img is None:
                print(f"❌ Could not read image: {image_path}")
                return None
                
            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Run OCR
            result = ocr.ocr(image_path)
            
            if not result:
                print("❌ No OCR result")
                return None
                
            # Extract text
            text_lines = []
            for line in result[0]:
                text = line[1][0]
                confidence = line[1][1]
                if confidence > 0.6:
                    text_lines.append(text)
                    
            raw_text = "\n".join(text_lines)
            print(f"📄 Raw OCR Text:\n{raw_text}")
            
            # Detect document type FIRST (before cleaning)
            doc_type = self.detect_document_type_improved(raw_text)
            print(f"📋 Document Type: {doc_type}")
            
            # MODIFIED: Preprocess text based on document type
            if doc_type == "AADHAAR":
                # First detect Aadhaar type to determine cleaning strategy
                aadhaar_type = self.detect_aadhaar_type(raw_text)
                print(f"🆔 Aadhaar Card Type: {aadhaar_type}")
                
                if aadhaar_type == "TYPE_A":
                    cleaned_text = self.preprocess_aadhaar_text(raw_text)
                else:
                    # For Type B, remove issue date and clean differently
                    cleaned_text = self.preprocess_type_b_aadhaar_text(raw_text)
                print(f"🧹 Cleaned Text ({aadhaar_type}):\n{cleaned_text}")
            elif doc_type == "PAN":
                # Detect PAN card type and preprocess accordingly
                pan_type = self.detect_pan_card_type(raw_text)
                print(f"🆔 PAN Card Type: {pan_type}")
                cleaned_text = self.preprocess_pan_text(raw_text, pan_type)
                print(f"🧹 Cleaned PAN Text ({pan_type}):\n{cleaned_text}")
            else:
                cleaned_text = raw_text  # Use raw text for other documents
            
            # Extract details
            details = self.extract_details(doc_type, cleaned_text, raw_text)
            self.print_results(details)
            
            result_data = {
                'file_name': Path(image_path).name,
                'file_type': 'IMAGE',
                'document_type': doc_type,
                'details': details,
                'raw_text': raw_text,
                'cleaned_text': cleaned_text,
                'processing_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            self.results.append(result_data)
            return result_data
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return None

    def validate_pan_number(self, pan_number):
        """
        Validate PAN number format
        A Permanent Account Number (PAN) is a 10-digit alphanumeric number
        Format: AAAAP1234A (5 letters, 4 digits, 1 letter)
        """
        if not pan_number:
            return False, "Empty PAN number"
        
        # Standard PAN pattern: 5 uppercase letters, 4 digits, 1 uppercase letter
        pan_pattern = r'^[A-Z]{5}[0-9]{4}[A-Z]{1}$'
        
        if re.match(pan_pattern, pan_number):
            return True, "Valid PAN number"
        else:
            # Additional validation: Check if it's 10 characters alphanumeric
            if len(pan_number) != 10:
                return False, f"Invalid length: {len(pan_number)} characters (should be 10)"
            
            if not pan_number.isalnum():
                return False, "Contains special characters (should be alphanumeric only)"
            
            # Check character distribution
            first_five = pan_number[:5]
            next_four = pan_number[5:9]
            last_one = pan_number[9]
            
            issues = []
            if not first_five.isalpha():
                issues.append("First 5 characters should be letters")
            if not next_four.isdigit():
                issues.append("Characters 6-9 should be digits")
            if not last_one.isalpha():
                issues.append("Last character should be a letter")
            
            if issues:
                return False, f"Format issues: {', '.join(issues)}"
            
            return False, "Invalid PAN format (should be 5 letters + 4 digits + 1 letter)"

    def detect_pan_card_type(self, text):
        """
        Detect PAN card type: Type A (new) or Type B (old)
        Type A (new): Has "Name", "Father's Name", "Date of Birth" fields
        Type B (old): No structured fields, simpler format
        """
        text_upper = text.upper()
        
        # Indicators for Type A (new PAN card)
        type_a_indicators = [
            "NAME",
            "FATHER'S NAME", 
            "FATHERS NAME",
            "FATHER NAME",
            "DATE OF BIRTH",
            "DOB"
        ]
        
        # Count Type A indicators
        type_a_score = sum(1 for indicator in type_a_indicators if indicator in text_upper)
        
        print(f"🔍 PAN Card Type Analysis:")
        print(f"   Type A (new) indicators found: {type_a_score}")
        
        if type_a_score >= 2:
            print("✅ Classifying as Type A - New PAN Card")
            return "TYPE_A"
        else:
            print("✅ Classifying as Type B - Old PAN Card")
            return "TYPE_B"

    def preprocess_pan_text(self, text, pan_type):
        """
        Preprocess PAN card text based on type
        """
        if pan_type == "TYPE_A":
            # For new PAN cards, minimal cleaning needed
            return text
        else:
            # For old PAN cards (Type B), remove specific lines and clean
            return self.preprocess_old_pan_text_improved(text)

    def preprocess_old_pan_text_improved(self, text):
        """
        IMPROVED: Preprocess old PAN card (Type B) text
        Remove "INCOME TAX DEPARTMENT" and "GOVT. OF INDIA" lines and other unwanted text
        """
        lines = text.split('\n')
        cleaned_lines = []
        
        # Comprehensive patterns to remove for old PAN cards
        patterns_to_remove = [
            r'INCOME TAX DEPARTMENT',
            r'INCOME TAXDEPARTMENT', 
            r'INCOME TAX',
            r'GOVT\. OF INDIA',
            r'GOVT OF INDIA',
            r'GOVT\.OF INDIA',
            r'GOVERNMENT OF INDIA',
            r'PERMANENT ACCOUNT NUMBER',
            r'SIGNATURE',
            r'^\d+$',  # Remove lines with only numbers
            r'^[A-Z]{1,2}$',  # Remove very short uppercase lines (like HR, 3R, etc.)
            r'^\d{8}$',  # Remove 8-digit numbers like 14122010
            r'^\$[a-z]+$',  # Remove lines like "$geikwodl"
            r'^[0-9]$',  # Remove single digits
            r'^[^A-Za-z0-9]{1,5}$',  # Remove lines with only special characters
        ]
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Check if line matches any pattern to remove
            should_remove = False
            for pattern in patterns_to_remove:
                if re.search(pattern, line, re.IGNORECASE):
                    should_remove = True
                    print(f"🗑️  Removing line (matches '{pattern}'): {line}")
                    break
            
            # Also remove lines that are too short and don't look like names
            if len(line) < 3 and not line.isalpha():
                should_remove = True
                
            # Remove obvious OCR errors (mixed case nonsense)
            if not should_remove and self.is_likely_ocr_error(line):
                should_remove = True
                print(f"🗑️  Removing OCR error: {line}")
                
            if not should_remove:
                cleaned_lines.append(line)
        
        cleaned_text = '\n'.join(cleaned_lines)
        print(f"🧹 IMPROVED Old PAN Card Cleaned Text:\n{cleaned_text}")
        return cleaned_text

    def is_likely_ocr_error(self, text):
        """
        Check if text looks like an OCR error
        """
        if len(text) < 4:
            return False
            
        # Check for mixed case with no spaces (likely OCR error)
        if re.match(r'^[A-Z][a-z]+[A-Z][a-z]+$', text) and not ' ' in text:
            return True
            
        # Check for random character sequences
        if re.match(r'^[a-z]+[A-Z]+[a-z]+$', text):
            return True
            
        return False

    def detect_document_type_improved(self, text):
        """
        Improved document type detection with comprehensive pattern matching
        """
        text_upper = text.upper()
        
        # Calculate scores for each document type
        scores = {
            "AADHAAR": 0,
            "PAN": 0, 
            "OFFER_LETTER": 0,
            "UNKNOWN": 0
        }
        
        # AADHAAR indicators
        aadhaar_indicators = [
            # Direct keywords
            r'AADHAAR', r'AADHAR', r'आधार', r'UIDAI',
            # Number patterns
            r'\d{4}\s?\d{4}\s?\d{4}',  # 12-digit Aadhaar pattern
            r'VID\s?:\s?\d{16}',  # Virtual ID
            r'\d{4}\s?\d{4}\s?\d{4}\s?\d{4}',  # 16-digit VID
            # Structural patterns
            r'GOVERNMENT OF INDIA',
            r'UNIQUE IDENTIFICATION',
            r'DOB\s?:\s?\d{2}/\d{2}/\d{4}',
            r'D0B\s?:\s?\d{2}/\d{2}/\d{4}',  # Handle OCR error
            r'YEAR OF BIRTH',
            r'FEMALE|MALE',
            # Common field patterns
            r'TO\s?:', r'NAME\s?:', r'ADDRESS\s?:'
        ]
        
        # PAN indicators
        pan_indicators = [
            r'PAN', r'PERMANENT ACCOUNT NUMBER',
            r'INCOME TAX', r'GOVT OF INDIA',
            r'[A-Z]{5}[0-9]{4}[A-Z]',  # PAN number pattern
            r'FATHER', r"FATHER'S NAME",
            r'SIGNATURE', r'DIGITAL SIGNATURE',
            r'DATE OF BIRTH', r'DOB'
        ]
        
        # OFFER LETTER indicators
        offer_indicators = [
            r'OFFER', r'DESIGNATION', r'JOINING',
            r'SALARY', r'COMPENSATION', r'ROLE',
            r'REPORTING', r'MANAGER', r'START DATE'
        ]
        
        # Score AADHAAR
        for pattern in aadhaar_indicators:
            if re.search(pattern, text_upper, re.IGNORECASE):
                scores["AADHAAR"] += 1
                # Special bonus for strong Aadhaar indicators
                if pattern in [r'\d{4}\s?\d{4}\s?\d{4}', r'VID\s?:\s?\d{16}']:
                    if re.search(pattern, text_upper):
                        scores["AADHAAR"] += 2  # Strong indicator
        
        # Score PAN
        for pattern in pan_indicators:
            if re.search(pattern, text_upper, re.IGNORECASE):
                scores["PAN"] += 1
                # Strong PAN indicator
                if pattern == r'[A-Z]{5}[0-9]{4}[A-Z]':
                    if re.search(pattern, text_upper):
                        scores["PAN"] += 3  # Very strong indicator
        
        # Score OFFER LETTER
        for pattern in offer_indicators:
            if re.search(pattern, text_upper, re.IGNORECASE):
                scores["OFFER_LETTER"] += 1
        
        print(f"🔍 Document Type Scores: {scores}")
        
        # Determine document type based on highest score
        max_score = max(scores.values())
        if max_score == 0:
            return "UNKNOWN"
        
        # Get the type with highest score
        doc_type = max(scores.items(), key=lambda x: x[1])[0]
        
        # Special case: If Aadhaar has 12-digit number, prioritize it
        if re.search(r'\d{4}\s?\d{4}\s?\d{4}', text) and scores["AADHAAR"] > 0:
            return "AADHAAR"
        
        return doc_type

    def detect_aadhaar_type(self, text):
        """
        Detect Aadhaar card type: Type A (old long card) or Type B (new small card)
        IMPROVED: Better detection based on address presence and structure
        """
        text_lower = text.lower()
        
        # Indicators for Type A (old long card) - STRONG indicators
        type_a_indicators = [
            'address', 'पता', 'स्थान', 'district', 'जिला', 'state', 'राज्य',
            'date of birth', 'जन्म तारीख', 'pin code', 'पिन कोड', 'location',
            'year of birth', 'care of', 'village', 'post', 's/o', 'd/o', 'w/o',
            'enrolmentno', 'enrollment', 'care of', 'c/o', 'father', 'mother'
        ]
        
        # Indicators for Type B (new small card) - WEAK indicators
        type_b_indicators = [
            'vid', 'virtual id', 'digilocker', 'डिजीलॉकर', 'qr', 'quick response',
            'downloaded from', 'secure qr', 'mAadhaar', 'mobile aadhaar'
        ]
        
        # Count indicators
        type_a_score = sum(1 for indicator in type_a_indicators if indicator in text_lower)
        type_b_score = sum(1 for indicator in type_b_indicators if indicator in text_lower)
        
        # Analyze structure - IMPROVED LOGIC
        lines = text.split('\n')
        line_count = len([line for line in lines if line.strip()])
        
        # Check for address block (strong Type A indicator)
        has_address_block = any('address' in line.lower() for line in lines)
        
        # Check for multi-line structure (Type A usually has more structured data)
        has_multiline_structure = line_count > 12
        
        # Check for enrollment number (Type A indicator)
        has_enrollment = any('enrolment' in line.lower() for line in lines)
        
        # Check for father/mother/guardian information (Type A indicator)
        has_guardian_info = any(keyword in text_lower for keyword in ['s/o', 'd/o', 'w/o', 'father', 'mother'])
        
        print(f"🔍 Aadhaar Type Analysis:")
        print(f"   Type A (old) score: {type_a_score}")
        print(f"   Type B (new) score: {type_b_score}")
        print(f"   Line count: {line_count}")
        print(f"   Has address block: {has_address_block}")
        print(f"   Has multi-line structure: {has_multiline_structure}")
        print(f"   Has enrollment: {has_enrollment}")
        print(f"   Has guardian info: {has_guardian_info}")
        
        # IMPROVED Decision logic - Prioritize Type A indicators
        # Strong Type A indicators
        if type_a_score >= 2 or has_address_block or has_enrollment or has_guardian_info:
            print("✅ Classifying as Type A - Strong indicators found")
            return "TYPE_A"
        
        # Moderate Type A indicators
        if type_a_score > 0 and has_multiline_structure:
            print("✅ Classifying as Type A - Moderate indicators with multi-line structure")
            return "TYPE_A"
        
        # Type B indicators (only if no strong Type A indicators)
        if type_b_score > type_a_score and type_a_score == 0:
            print("✅ Classifying as Type B - Type B indicators with no Type A indicators")
            return "TYPE_B"
        
        # Fallback based on line count and structure
        if line_count > 15 or has_multiline_structure:
            print("✅ Classifying as Type A - Based on line count/structure")
            return "TYPE_A"
        else:
            print("✅ Classifying as Type B - Based on compact structure")
            return "TYPE_B"

    def preprocess_aadhaar_text(self, text):
        """Remove unwanted informational text from Type A Aadhaar"""
        lines = text.split('\n')
        cleaned_lines = []
        
        # Comprehensive patterns to remove (all informational text)
        patterns_to_remove = [
            # Aadhaar informational lines
            r'Aadhaar is a proof f? identity',
            r'Aadhaar is a proof of identity',
            r'not of citizenship',
            r'Authentication',
            r'This is electronically generated letter',
            r'mAadharApp',
            r'mAadhaar App',
            r'Aadhaar is valid throughout the country',
            r'Aadhaar helps you avail various Government',
            r'and non-Government services easily',
            r'Keep your mobile number',
            r'email ID updated',
            r'Carry Aadhaar in your smart phone',
            r'use mAadhaar App',
            r'Verify identity using Secure QR Code',
            r'Offline XML',
            r'Online Authentication',
            r'INFORMATION',
            r'Government of India',
            r'Unique Identification Authority of India',
            r'Your Aadhaar No',
            r'EnrolmentNo\.\d+/\d+/\d+',
            # Remove lines with only special characters or very short
            r'^[^A-Za-z0-9]{1,5}$',
            r'^\d{1,3}$'
        ]
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Check if line matches any pattern to remove
            should_remove = False
            for pattern in patterns_to_remove:
                if re.search(pattern, line, re.IGNORECASE):
                    should_remove = True
                    break
            
            # Also remove lines that are just dates in various formats (but keep DOB lines)
            # Only remove standalone dates that don't have DOB context
            if re.match(r'^\d{1,2}[-/]\d{1,2}[-/]\d{4}$', line) and 'DOB' not in line.upper():
                should_remove = True
                
            # Remove lines that are mostly special characters
            if re.match(r'^[^A-Za-z0-9\s]{3,}$', line):
                should_remove = True
                
            if not should_remove:
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)

    def preprocess_type_b_aadhaar_text(self, text):
        """
        Preprocess Type B Aadhaar text - Remove issue date and clean for proper extraction
        FIXED: Remove issue date line and keep only essential information
        """
        lines = text.split('\n')
        cleaned_lines = []
        
        print("🔧 Preprocessing Type B Aadhaar - Removing issue date...")
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Remove issue date lines - CRITICAL FIX
            if re.match(r'^Date:\s?\d{2}/\d{2}/\d{4}$', line, re.IGNORECASE):
                print(f"🗑️  Removing issue date line: {line}")
                continue
                
            # Remove other informational text but keep name, DOB, gender, Aadhaar number
            patterns_to_remove = [
                r'Aadhaar is a proof',
                r'not of citizenship',
                r'Authentication',
                r'This is electronically generated',
                r'mAadhaar',
                r'Verify identity',
                r'Offline XML',
                r'Online Authentication',
                r'Download Date',
                r'Issue Date',
                r'INFORMATION',
                r'Government of India',
                r'Unique Identification Authority',
                r'Your Aadhaar No',
                # Remove lines with only special characters
                r'^[^A-Za-z0-9]{1,5}$',
                r'^\d{1,3}$'
            ]
            
            should_remove = False
            for pattern in patterns_to_remove:
                if re.search(pattern, line, re.IGNORECASE):
                    should_remove = True
                    break
            
            if not should_remove:
                cleaned_lines.append(line)
        
        cleaned_text = '\n'.join(cleaned_lines)
        print(f"🧹 Type B Cleaned Text:\n{cleaned_text}")
        return cleaned_text

    def process_pdf(self, pdf_path):
        """Process PDF file"""
        print(f"\n📄 Processing PDF: {Path(pdf_path).name}")
        
        try:
            doc = fitz.open(pdf_path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            
            print(f"📄 PDF Text:\n{text[:500]}...")
            
            doc_type = self.detect_document_type_improved(text)
            details = self.extract_offer_details(text)
            
            self.print_results(details)
            
            result_data = {
                'file_name': Path(pdf_path).name,
                'file_type': 'PDF',
                'document_type': doc_type,
                'details': details,
                'raw_text': text,
                'cleaned_text': text,  # No cleaning for PDFs
                'processing_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            self.results.append(result_data)
            return result_data
            
        except Exception as e:
            print(f"❌ PDF Error: {str(e)}")
            return None

    def extract_details(self, doc_type, cleaned_text, raw_text):
        """Extract details based on document type"""
        if doc_type == "PAN":
            return self.extract_pan_details(cleaned_text, raw_text)
        elif doc_type == "AADHAAR":
            return self.extract_aadhaar_details(cleaned_text, raw_text)
        elif doc_type == "OFFER_LETTER":
            return self.extract_offer_details(raw_text)
        else:
            return {"info": "Document type not specifically supported"}

    def extract_pan_details(self, cleaned_text, raw_text):
        """Extract PAN card details with type classification"""
        # First detect PAN card type
        pan_type = self.detect_pan_card_type(raw_text)
        
        if pan_type == "TYPE_A":
            return self.extract_new_pan_details_improved(raw_text)
        else:
            return self.extract_old_pan_details_improved(cleaned_text, raw_text)

    def extract_pan_number_enhanced(self, text):
        """
        Enhanced PAN number extraction with validation
        """
        # Standard PAN pattern: 5 uppercase letters, 4 digits, 1 uppercase letter
        pan_pattern = r'[A-Z]{5}[0-9]{4}[A-Z]'
        
        pan_match = re.search(pan_pattern, text)
        if pan_match:
            pan_number = pan_match.group()
            is_valid, validation_message = self.validate_pan_number(pan_number)
            
            result = {
                'number': pan_number,
                'is_valid': is_valid,
                'validation_message': validation_message
            }
            
            print(f"✅ PAN Number Found: {pan_number}")
            print(f"   Validation: {validation_message}")
            
            return result
        else:
            # Fallback: Look for any 10-character alphanumeric sequence
            fallback_pattern = r'\b[A-Z0-9]{10}\b'
            fallback_match = re.search(fallback_pattern, text)
            
            if fallback_match:
                fallback_pan = fallback_match.group()
                is_valid, validation_message = self.validate_pan_number(fallback_pan)
                
                result = {
                    'number': fallback_pan,
                    'is_valid': is_valid,
                    'validation_message': validation_message
                }
                
                print(f"⚠️  Fallback PAN Found: {fallback_pan}")
                print(f"   Validation: {validation_message}")
                
                return result
        
        # No PAN number found
        result = {
            'number': None,
            'is_valid': False,
            'validation_message': 'PAN number not found in document'
        }
        
        print("❌ No PAN number found")
        return result

    def extract_new_pan_details_improved(self, raw_text):
        """
        IMPROVED: Extract details from new PAN card (Type A)
        FIXED: Better Father's Name extraction to avoid dates and numbers
        """
        details = {}
        details['PAN Card Type'] = "Type A - New PAN Card"
        
        lines = [line.strip() for line in raw_text.split('\n') if line.strip()]
        
        print(f"🔍 IMPROVED New PAN Card Extraction with {len(lines)} lines")
        
        # Enhanced PAN Number extraction with validation
        pan_result = self.extract_pan_number_enhanced(raw_text)
        details['PAN Number'] = pan_result['number']
        details['PAN Validation'] = pan_result['is_valid']
        
        # Extract fields using improved keyword matching
        for i, line in enumerate(lines):
            line_upper = line.upper()
            
            # Name extraction
            if 'NAME' in line_upper and 'FATHER' not in line_upper:
                name_match = re.search(r'NAME[:\s]*([A-Z\s]+)', line, re.IGNORECASE)
                if name_match:
                    details['Name'] = name_match.group(1).strip()
                elif i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    if next_line and not any(keyword in next_line.upper() for keyword in ['FATHER', 'DATE', 'DOB', 'INCOME']):
                        details['Name'] = next_line
            
            # IMPROVED: Father's Name extraction - Skip dates and numbers
            elif any(keyword in line_upper for keyword in ["FATHER'S NAME", "FATHERS NAME", "FATHER NAME"]):
                father_match = re.search(r"(?:FATHER'?S? NAME)[:\s]*([A-Z\s]+)", line, re.IGNORECASE)
                if father_match:
                    potential_father_name = father_match.group(1).strip()
                    # Check if it's a valid name (not a date/number)
                    if self.is_valid_person_name_improved(potential_father_name):
                        details["Father's Name"] = potential_father_name
                        print(f"✅ Father's Name extracted from same line: {potential_father_name}")
                else:
                    # Look at next lines for valid father's name
                    father_found = False
                    for j in range(i+1, min(i+4, len(lines))):  # Check next 3 lines
                        candidate = lines[j].strip()
                        if candidate and self.is_valid_person_name_improved(candidate):
                            # Additional check: make sure it's not the person's name again
                            if 'Name' not in details or candidate != details['Name']:
                                details["Father's Name"] = candidate
                                father_found = True
                                print(f"✅ Father's Name found in line {j+1}: {candidate}")
                                break
                    
                    if not father_found:
                        details["Father's Name"] = "Not Available"
                        print("❌ No valid Father's Name found")
        
        # Date of Birth extraction
        dob_found = False
        for line in lines:
            line_upper = line.upper()
            if any(keyword in line_upper for keyword in ['DATE OF BIRTH', 'DOB', 'BIRTH']):
                dob_match = re.search(r'(?:DATE OF BIRTH|DOB|BIRTH)[:\s]*(\d{2}/\d{2}/\d{4})', line, re.IGNORECASE)
                if dob_match:
                    details['Date of Birth'] = dob_match.group(1)
                    dob_found = True
                    break
                else:
                    date_match = re.search(r'(\d{2}/\d{2}/\d{4})', line)
                    if date_match:
                        details['Date of Birth'] = date_match.group(1)
                        dob_found = True
                        break
        
        if not dob_found:
            date_match = re.search(r'(\d{2}/\d{2}/\d{4})', raw_text)
            if date_match:
                details['Date of Birth'] = date_match.group(1)
            else:
                details['Date of Birth'] = "No DOB"
        
        return details

    def extract_old_pan_details_improved(self, cleaned_text, raw_text):
        """
        FIXED: Extract details from old PAN card (Type B)
        IMPROVED: Better logic to find actual name and father's name by analyzing structure
        """
        details = {}
        details['PAN Card Type'] = "Type B - Old PAN Card"
        
        lines = [line.strip() for line in cleaned_text.split('\n') if line.strip()]
        raw_lines = [line.strip() for line in raw_text.split('\n') if line.strip()]
        
        print(f"🔍 FIXED Old PAN Card Extraction with {len(lines)} lines")
        
        # Enhanced PAN Number extraction with validation
        pan_result = self.extract_pan_number_enhanced(raw_text)
        details['PAN Number'] = pan_result['number']
        details['PAN Validation'] = pan_result['is_valid']
        
        # FIXED: Analyze the structure of old PAN cards
        # Pattern: Usually the actual names come after government text and before date
        name_candidates = []
        father_name_candidates = []
        
        # Look for lines that look like proper names (multiple words, proper case)
        for line in lines:
            if self.is_valid_person_name_improved(line):
                name_candidates.append(line)
                print(f"✅ Valid name candidate: {line}")
        
        print(f"🔍 Found {len(name_candidates)} name candidates: {name_candidates}")
        
        # FIXED: Use structural analysis - in old PAN cards, the pattern is usually:
        # [junk/OCR errors]
        # [Person's Name] 
        # [Father's Name]
        # [Date of Birth]
        # [PAN Number]
        
        # Strategy 1: Look for the two longest valid names that appear before the date
        date_index = -1
        for i, line in enumerate(lines):
            if re.search(r'\d{2}/\d{2}/\d{4}', line):
                date_index = i
                break
        
        if date_index >= 2:
            # Take the two lines before the date as name and father's name
            potential_name = lines[date_index - 2]
            potential_father_name = lines[date_index - 1]
            
            if self.is_valid_person_name_improved(potential_name):
                details['Name'] = potential_name
                print(f"✅ Name found before date: {potential_name}")
            else:
                details['Name'] = "Not Found"
                
            if self.is_valid_person_name_improved(potential_father_name):
                details["Father's Name"] = potential_father_name
                print(f"✅ Father's Name found before date: {potential_father_name}")
            else:
                details["Father's Name"] = "Not Available"
                
        elif len(name_candidates) >= 2:
            # Use the first two valid name candidates
            details['Name'] = name_candidates[0]
            details["Father's Name"] = name_candidates[1]
            print(f"✅ Using first two name candidates")
            
        elif len(name_candidates) == 1:
            details['Name'] = name_candidates[0]
            details["Father's Name"] = "Not Available"
            print(f"✅ Using single name candidate")
            
        else:
            # Fallback: Use the first two substantial lines
            substantial_lines = [line for line in lines if len(line) > 3 and any(c.isalpha() for c in line)]
            
            # Remove obvious junk
            filtered_lines = []
            for line in substantial_lines:
                if not any(keyword in line.upper() for keyword in ['GOVT', 'INCOME', 'TAX', 'DEPARTMENT', 'INDIA', 'PERMANENT', 'ACCOUNT', 'NUMBER']):
                    if not re.match(r'^[a-z]+[A-Z]+[a-z]+$', line):  # Remove OCR errors
                        filtered_lines.append(line)
            
            print(f"🔍 Filtered substantial lines: {filtered_lines}")
            
            if len(filtered_lines) >= 2:
                details['Name'] = filtered_lines[0]
                details["Father's Name"] = filtered_lines[1]
            elif len(filtered_lines) == 1:
                details['Name'] = filtered_lines[0]
                details["Father's Name"] = "Not Available"
            else:
                details['Name'] = "Not Found"
                details["Father's Name"] = "Not Available"
        
        # Date of Birth extraction - look for date pattern
        date_match = re.search(r'(\d{2}/\d{2}/\d{4})', raw_text)
        if date_match:
            details['Date of Birth'] = date_match.group(1)
            print(f"✅ Date of Birth extracted: {date_match.group(1)}")
        else:
            details['Date of Birth'] = "No DOB"
        
        return details

    def is_valid_person_name_improved(self, text):
        """
        IMPROVED: Check if text looks like a valid person name
        More strict validation for PAN cards - REJECTS DATES AND NUMBERS
        """
        if not text or len(text) < 2:
            return False
        
        # Remove common false positives for PAN cards
        false_positives = [
            'GOVT', 'INDIA', 'INCOME', 'TAX', 'DEPARTMENT',
            'PERMANENT', 'ACCOUNT', 'NUMBER', 'SIGNATURE',
            'DATE', 'BIRTH', 'FATHER', 'NAME', 'HR', '3R',
            'GOVT.OF INDIA', 'INCOME TAXDEPARTMENT', 'INCOME TAX'
        ]
        
        if text.upper() in [fp.upper() for fp in false_positives]:
            return False
        
        # Should contain alphabetic characters
        if not any(c.isalpha() for c in text):
            return False
        
        # Should not be only numbers or special characters
        if re.match(r'^[\d\s\W]+$', text):
            return False
        
        # Should not contain digits (names don't usually have numbers)
        # IMPROVED: More strict check for dates and numbers
        if any(c.isdigit() for c in text):
            # Check if it's a date pattern (like 17012019, 20/02/1997, etc.)
            date_patterns = [
                r'^\d{8}$',  # 17012019
                r'^\d{2}/\d{2}/\d{4}$',  # 20/02/1997
                r'^\d{2}-\d{2}-\d{4}$',  # 20-02-1997
                r'^\d{1,2}[-/]\d{1,2}[-/]\d{4}$'  # Any date format
            ]
            for pattern in date_patterns:
                if re.match(pattern, text):
                    return False
            return False  # Reject any text with numbers for names
        
        # Should have reasonable name pattern
        # At least one space or reasonable length between 3-30 characters
        if len(text) >= 3 and len(text) <= 30:
            # Check if it looks like a person name (contains letters and possibly spaces)
            if re.match(r'^[A-Za-z\s\.]+$', text):
                # Should not be all uppercase with many words (like headers)
                words = text.split()
                if len(words) <= 3:  # Reasonable number of words for a name
                    # Check if it's not an obvious OCR error
                    if not re.match(r'^[a-z]+[A-Z]+[a-z]+$', text):  # Mixed case nonsense
                        return True
        
        return False

    # ... (keep all other methods the same as in the previous complete code)

    def extract_aadhaar_details(self, cleaned_text, raw_text):
        """Extract Aadhaar card details with Aadhaar type detection"""
        # First detect Aadhaar type
        aadhaar_type = self.detect_aadhaar_type(raw_text)
        print(f"🆔 Aadhaar Card Type: {aadhaar_type}")
        
        # Use appropriate parser based on type
        if aadhaar_type == "TYPE_A":
            return self.extract_type_a_aadhaar_improved(cleaned_text, raw_text)
        else:
            return self.extract_type_b_aadhaar_improved(cleaned_text, raw_text)

    def extract_type_a_aadhaar_improved(self, cleaned_text, raw_text):
        """
        IMPROVED: Extract details from Type A (old long card) Aadhaar
        FIXED: Only use DOB from proper DOB patterns, ignore Download/Issue dates
        """
        details = {}
        details['Aadhaar Type'] = "Type A - Old Long Card"
        
        lines = [line.strip() for line in cleaned_text.split('\n') if line.strip()]
        raw_lines = [line.strip() for line in raw_text.split('\n') if line.strip()]
        
        print(f"🔍 Processing Type A Aadhaar with {len(lines)} lines")
        
        # Extract Aadhaar number
        aadhaar_number = self.extract_aadhaar_number(raw_lines, cleaned_text)
        if aadhaar_number:
            details['Aadhaar Number'] = aadhaar_number
        
        # Name extraction for Type A
        name = self.extract_aadhaar_name_comprehensive(lines, raw_lines)
        if name:
            details['Name'] = name
            
        # IMPROVED: DOB extraction for Type A - Only use proper DOB patterns
        dob = self.extract_aadhaar_dob_comprehensive(lines, raw_lines)
        if dob:
            details['Date of Birth'] = dob
        else:
            details['Date of Birth'] = "No DOB Found"
            
        # Gender extraction for Type A
        gender = self.extract_aadhaar_gender_comprehensive(lines, raw_lines)
        if gender:
            details['Gender'] = gender
            
        # Extract Download Date and Issue Date separately (for information only)
        download_date = self.extract_download_date(raw_lines)
        if download_date:
            details['Download Date'] = download_date
            
        issue_date = self.extract_issue_date_aadhaar(raw_lines)
        if issue_date:
            details['Issue Date'] = issue_date
            
        # Address extraction for Type A with structured parsing
        address_components = self.extract_structured_address(lines, raw_lines)
        if address_components:
            details['Address'] = address_components.get('full_address', 'No Address Found')
            # Add structured address components
            details['Address Components'] = {
                'house_building': address_components.get('house_building', ''),
                'street_area': address_components.get('street_area', ''),
                'landmark': address_components.get('landmark', ''),
                'village_town_city': address_components.get('village_town_city', ''),
                'post_office': address_components.get('post_office', ''),
                'district': address_components.get('district', ''),
                'state': address_components.get('state', ''),
                'pincode': address_components.get('pincode', ''),
                'country': address_components.get('country', 'India')
            }
        else:
            details['Address'] = "No Address Found"
            details['Address Components'] = {}
            
        return details

    def extract_aadhaar_dob_comprehensive(self, lines, raw_lines):
        """
        IMPROVED: Comprehensive DOB extraction for Aadhaar 
        FIXED: Only consider dates that come after DOB patterns, ignore Download/Issue dates
        """
        print("🔍 Comprehensive DOB Extraction (Type A)...")
        
        # Primary patterns - only look for dates that come after DOB indicators
        dob_patterns = [
            # Pattern: DOB: dd/mm/yyyy or DOB dd/mm/yyyy
            r'DOB[:\s]*(\d{2}/\d{2}/\d{4})',
            # Pattern: D0B: dd/mm/yyyy (OCR error handling)
            r'D0B[:\s]*(\d{2}/\d{2}/\d{4})',
            # Pattern: /DOB: dd/mm/yyyy or /DOB dd/mm/yyyy
            r'\/DOB[:\s]*(\d{2}/\d{2}/\d{4})',
            # Pattern: /D0B: dd/mm/yyyy (OCR error handling)
            r'\/D0B[:\s]*(\d{2}/\d{2}/\d{4})',
            # Pattern: Date of Birth: dd/mm/yyyy
            r'Date of Birth[:\s]*(\d{2}/\d{2}/\d{4})',
            # Pattern: Year of Birth: yyyy
            r'Year of Birth[:\s]*(\d{4})'
        ]
        
        # First pass: Look for explicit DOB patterns
        for line in lines:
            for pattern in dob_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    dob = match.group(1)
                    print(f"✅ DOB found with explicit pattern '{pattern}': {dob}")
                    
                    # If it's just a year (YYYY), format it as 01/01/YYYY
                    if len(dob) == 4 and dob.isdigit():
                        dob = f"01/01/{dob}"
                        print(f"✅ Formatted year-only DOB to: {dob}")
                    
                    return dob
        
        # Second pass: Look for DOB in specific formats that might have OCR errors
        for line in lines:
            # Look for patterns like "DOB16-05" or "DOB 16-05" and convert to date
            dob_compact = re.search(r'DOB[:\s]*(\d{2})[-/]?(\d{2})', line, re.IGNORECASE)
            if dob_compact:
                day = dob_compact.group(1)
                month = dob_compact.group(2)
                # Assume current century for year
                current_year = datetime.now().year
                century = current_year // 100 * 100
                dob = f"{day}/{month}/{century}"
                print(f"✅ DOB found in compact format: {dob}")
                return dob
                
            # Look for patterns like "D0B16-05" (OCR error)
            dob_compact_error = re.search(r'D0B[:\s]*(\d{2})[-/]?(\d{2})', line, re.IGNORECASE)
            if dob_compact_error:
                day = dob_compact_error.group(1)
                month = dob_compact_error.group(2)
                current_year = datetime.now().year
                century = current_year // 100 * 100
                dob = f"{day}/{month}/{century}"
                print(f"✅ DOB found in compact format (OCR error): {dob}")
                return dob
        
        print("❌ No valid DOB found with DOB patterns")
        return None

    def extract_download_date(self, raw_lines):
        """Extract download date from raw text (for information only)"""
        for line in raw_lines:
            download_match = re.search(r'Download Date[:\s]*(\d{2}/\d{2}/\d{4})', line, re.IGNORECASE)
            if download_match:
                print(f"ℹ️  Download Date found: {download_match.group(1)}")
                return download_match.group(1)
        return None

    def extract_issue_date_aadhaar(self, raw_lines):
        """Extract issue date from raw text (for information only)"""
        for line in raw_lines:
            issue_match = re.search(r'Issue Date[:\s]*(\d{2}/\d{2}/\d{4})', line, re.IGNORECASE)
            if issue_match:
                print(f"ℹ️  Issue Date found: {issue_match.group(1)}")
                return issue_match.group(1)
        return None

    def extract_structured_address(self, cleaned_lines, raw_lines):
        """
        Extract structured address components from Type A Aadhaar
        """
        print("🔍 Extracting structured address components...")
        
        address_components = {
            'house_building': '',
            'street_area': '',
            'landmark': '',
            'village_town_city': '',
            'post_office': '',
            'district': '',
            'state': '',
            'pincode': '',
            'country': 'India',
            'full_address': ''
        }
        
        # Patterns for structured address components
        patterns = {
            'village_town_city': r'VTC:\s*(.+)',
            'post_office': r'PO:\s*(.+)',
            'district': r'District:\s*(.+)',
            'state': r'State:\s*(.+)',
            'pincode': r'PIN Code:\s*(\d+)'
        }
        
        # Extract structured components from cleaned text
        for line in cleaned_lines:
            for component, pattern in patterns.items():
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    address_components[component] = match.group(1).strip()
                    print(f"✅ {component.replace('_', ' ').title()}: {address_components[component]}")
        
        # Extract house/building and street from address block
        address_block = self.extract_type_a_address_block(raw_lines, cleaned_lines)
        if address_block:
            address_components['full_address'] = address_block
            # Parse address block for house/building and street
            self.parse_address_block(address_block, address_components)
        
        # Build full address from components if not already available
        if not address_components['full_address']:
            address_parts = []
            if address_components['house_building']:
                address_parts.append(address_components['house_building'])
            if address_components['street_area']:
                address_parts.append(address_components['street_area'])
            if address_components['village_town_city']:
                address_parts.append(address_components['village_town_city'])
            if address_components['district']:
                address_parts.append(address_components['district'])
            if address_components['state']:
                address_parts.append(address_components['state'])
            if address_components['pincode']:
                address_parts.append(address_components['pincode'])
            
            if address_parts:
                address_components['full_address'] = ', '.join(address_parts)
        
        return address_components

    def parse_address_block(self, address_block, address_components):
        """
        Parse address block to extract house/building and street information
        """
        # Clean the address block - remove unwanted patterns
        clean_address = self.clean_address_text(address_block)
        
        # Split address by commas and analyze parts
        address_parts = [part.strip() for part in clean_address.split(',') if part.strip()]
        
        print(f"🔍 Parsing address parts: {address_parts}")
        
        # Heuristic: First part is usually house/building
        if address_parts:
            # Look for house number patterns
            first_part = address_parts[0]
            if re.search(r'\d+', first_part) or any(keyword in first_part.upper() for keyword in ['NO.', 'HOUSE', 'BUILDING', 'FLAT']):
                address_components['house_building'] = first_part
                print(f"✅ House/Building: {first_part}")
            
            # Second part might be street/area
            if len(address_parts) > 1:
                second_part = address_parts[1]
                if not any(keyword in second_part.upper() for keyword in ['S/O', 'D/O', 'W/O', 'C/O']):
                    address_components['street_area'] = second_part
                    print(f"✅ Street/Area: {second_part}")
            
            # Look for landmark in subsequent parts
            for part in address_parts[2:]:
                if any(keyword in part.upper() for keyword in ['NEAR', 'OPP', 'BEHIND', 'NEXT TO']):
                    address_components['landmark'] = part
                    print(f"✅ Landmark: {part}")
                    break

    def clean_address_text(self, address_text):
        """
        Clean address text by removing unwanted patterns and information
        """
        # Remove common unwanted patterns
        unwanted_patterns = [
            r'S/O\s+[^,]+',  # Remove S/O information
            r'D/O\s+[^,]+',  # Remove D/O information  
            r'W/O\s+[^,]+',  # Remove W/O information
            r'C/O\s+[^,]+',  # Remove C/O information
            r'helpuidai\.gov\.in.*',  # Remove website info
            r'www\.uidai\.gov\.in.*',  # Remove website info
            r'\b\d{4}\b.*$',  # Remove trailing numbers (like 1947)
            r'XXXXXXXX\d+',   # Remove Aadhaar number patterns
            r'Address:\s*',   # Remove Address: prefix
        ]
        
        cleaned = address_text
        for pattern in unwanted_patterns:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # Remove extra commas and whitespace
        cleaned = re.sub(r',\s*,', ',', cleaned)  # Remove double commas
        cleaned = re.sub(r'\s+', ' ', cleaned)    # Remove extra spaces
        cleaned = cleaned.strip(' ,')            # Remove leading/trailing commas and spaces
        
        print(f"🧹 Cleaned address: {cleaned}")
        return cleaned

    def extract_type_a_address_block(self, raw_lines, cleaned_lines):
        """Extract address block from Type A Aadhaar"""
        # Look for address section in raw text
        for i, line in enumerate(raw_lines):
            if 'Address:' in line:
                address_start = line.find('Address:') + len('Address:')
                address_part = line[address_start:].strip()
                
                address_lines = [address_part] if address_part else []
                
                for j in range(i+1, len(raw_lines)):
                    next_line = raw_lines[j].strip()
                    if self.should_stop_address_capture(next_line):
                        break
                    if next_line and len(next_line) > 3:
                        address_lines.append(next_line)
                
                if address_lines:
                    return ", ".join(address_lines)
        
        return None

    def extract_type_b_aadhaar_improved(self, cleaned_text, raw_text):
        """
        Extract details from Type B (new small card) Aadhaar
        FIXED: Correctly handle name, DOB, and separate issue date
        """
        details = {}
        details['Aadhaar Type'] = "Type B - New Small Card"
        
        lines = [line.strip() for line in cleaned_text.split('\n') if line.strip()]
        raw_lines = [line.strip() for line in raw_text.split('\n') if line.strip()]
        
        print(f"🔍 Processing Type B Aadhaar with {len(lines)} lines")
        
        # Extract Aadhaar number
        aadhaar_number = self.extract_aadhaar_number(raw_lines, cleaned_text)
        if aadhaar_number:
            details['Aadhaar Number'] = aadhaar_number
        
        # IMPROVED: Name extraction for Type B - Look for proper name patterns
        name = self.extract_type_b_name_improved(lines, raw_lines)
        if name:
            details['Name'] = name
        else:
            # Fallback
            name = self.extract_aadhaar_name_comprehensive(lines, raw_lines)
            if name:
                details['Name'] = name
            
        # IMPROVED: DOB extraction for Type B - Specifically look for /DOB pattern
        dob = self.extract_type_b_dob_improved(lines, raw_lines)
        if dob:
            details['Date of Birth'] = dob
        else:
            # Fallback
            dob = self.extract_aadhaar_dob_comprehensive(lines, raw_lines)
            if dob:
                details['Date of Birth'] = dob
            
        # Gender extraction for Type B
        gender = self.extract_aadhaar_gender_comprehensive(lines, raw_lines)
        if gender:
            details['Gender'] = gender
            
        # Extract Issue Date from raw text (removed from cleaned text)
        issue_date = self.extract_issue_date(raw_lines)
        if issue_date:
            details['Issue Date'] = issue_date
            
        # Type B cards don't have address
        details['Address'] = "Not Available in New Small Card"
        details['Address Components'] = {}
            
        return details

    def extract_type_b_name_improved(self, cleaned_lines, raw_lines):
        """
        Extract name from Type B Aadhaar
        FIXED: Look for proper name format and avoid date confusion
        """
        print("🔍 Improved Type B Name Extraction...")
        
        # Strategy 1: Look for name patterns in cleaned text (without issue date)
        for line in cleaned_lines:
            if self.is_valid_name_improved(line) and len(line) > 3:
                # Check if it's not a date or other field
                if not any(keyword in line.upper() for keyword in ['DOB', 'DATE:', 'MALE', 'FEMALE', 'ISSUE']):
                    if self.looks_like_person_name(line):
                        print(f"✅ Name found via pattern: {line}")
                        return line
        
        # Strategy 2: Look for line above DOB in cleaned text
        for i, line in enumerate(cleaned_lines):
            # Look for DOB pattern in current line
            if re.search(r'\/?D0?B[:\s]*\d{2}/\d{2}/\d{4}', line, re.IGNORECASE):
                print(f"✅ Found DOB line at index {i}: {line}")
                # Check if there's a line above this one
                if i > 0:
                    potential_name = cleaned_lines[i-1].strip()
                    print(f"🔍 Checking line above DOB: '{potential_name}'")
                    
                    if self.is_valid_name_improved(potential_name) and self.looks_like_person_name(potential_name):
                        print(f"✅ Valid name found above DOB: {potential_name}")
                        return potential_name
        
        # Strategy 3: Look for the first substantial line that looks like a name
        for line in cleaned_lines:
            if (self.is_valid_name_improved(line) and 
                len(line) > 3 and 
                self.looks_like_person_name(line) and
                not any(keyword in line.upper() for keyword in ['GOVERNMENT', 'INDIA', 'DATE:', 'DOB'])):
                print(f"✅ Name found as first valid line: {line}")
                return line
        
        print("❌ No valid name found in Type B Aadhaar")
        return None

    def extract_type_b_dob_improved(self, cleaned_lines, raw_lines):
        """
        Extract DOB from Type B Aadhaar
        FIXED: Specifically look for /DOB pattern and avoid issue date confusion
        """
        print("🔍 Improved Type B DOB Extraction...")
        
        # Look specifically for /DOB or DOB pattern followed by date
        patterns = [
            r'\/D0?B[:\s]*(\d{2}/\d{2}/\d{4})',  # /DOB or /D0B pattern
            r'DOB[:\s]*(\d{2}/\d{2}/\d{4})',     # DOB pattern
            r'D0B[:\s]*(\d{2}/\d{2}/\d{4})',     # D0B pattern (OCR error),
        ]
        
        for line in cleaned_lines:
            for pattern in patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    dob = match.group(1)
                    print(f"✅ DOB found with pattern '{pattern}': {dob}")
                    return dob
        
        # Fallback: Look for date patterns but exclude issue date format
        for line in cleaned_lines:
            # Look for date but exclude lines with "Date:" prefix (issue date)
            if 'Date:' not in line:
                date_match = re.search(r'(\d{2}/\d{2}/\d{4})', line)
                if date_match:
                    print(f"⚠️  DOB found via fallback: {date_match.group(1)}")
                    return date_match.group(1)
        
        print("❌ No valid DOB found in Type B Aadhaar")
        return None

    def extract_issue_date(self, raw_lines):
        """Extract issue date from raw text (removed from cleaned text)"""
        for line in raw_lines:
            issue_match = re.search(r'Date:\s?(\d{2}/\d{2}/\d{4})', line, re.IGNORECASE)
            if issue_match:
                print(f"✅ Issue Date found: {issue_match.group(1)}")
                return issue_match.group(1)
        return None

    def extract_aadhaar_number(self, raw_lines, cleaned_text):
        """Extract Aadhaar number from text"""
        # Look for 12-digit pattern (with or without spaces)
        patterns = [
            r'\d{4}\s?\d{4}\s?\d{4}',
            r'\d{12}'
        ]
        
        for line in raw_lines:
            for pattern in patterns:
                match = re.search(pattern, line)
                if match:
                    number = match.group()
                    # Basic validation: should be 12 digits
                    if len(re.sub(r'\s', '', number)) == 12:
                        return number
        return None

    def extract_aadhaar_name_comprehensive(self, lines, raw_lines):
        """Comprehensive name extraction for Aadhaar - IMPROVED"""
        print("🔍 Using comprehensive name extraction...")
        
        # Strategy 1: Look for name after "To" keyword
        for line in lines:
            if line.upper().startswith('TO:'):
                name_part = line[3:].strip()
                if self.is_valid_name_improved(name_part):
                    print(f"✅ Name found after 'To:': {name_part}")
                    return name_part
        
        # Strategy 2: Look for person name patterns first
        for line in lines:
            if self.looks_like_person_name(line) and self.is_valid_name_improved(line):
                print(f"✅ Name found via person name pattern: {line}")
                return line
        
        # Strategy 3: Look for common name patterns
        for line in lines:
            if self.is_valid_name_improved(line) and len(line) > 3:
                # Check if it's not other field values
                if not any(keyword in line.upper() for keyword in ['DOB', 'MALE', 'FEMALE', 'VID', 'GOVERNMENT', 'ISSUE', 'HRHRR']):
                    print(f"✅ Name found via pattern matching: {line}")
                    return line
        
        # Strategy 4: First substantial line that looks like a name
        for line in lines:
            if (self.is_valid_name_improved(line) and 
                len(line) > 3 and 
                not any(keyword in line.upper() for keyword in ['GOVERNMENT', 'INDIA', 'ISSUE', 'DATE', 'HRHRR'])):
                print(f"✅ Name found as first valid line: {line}")
                return line
        
        print("❌ No name found via comprehensive extraction")
        return None

    def extract_aadhaar_gender_comprehensive(self, lines, raw_lines):
        """Comprehensive gender extraction for Aadhaar"""
        for line in lines:
            gender_match = re.search(r'\b(MALE|FEMALE|OTHER)\b', line, re.IGNORECASE)
            if gender_match:
                return gender_match.group(0).title()
        return None

    def is_valid_name_improved(self, text):
        """Improved name validation - More flexible for OCR errors"""
        if not text or len(text) < 2:
            return False
        
        # Remove common false positives
        false_positives = [
            'HRHRR', 'GOVERNMENT', 'INDIA', 'ISSUE', 'DATE',
            'AADHAAR', 'AADHAR', 'UIDAI', 'VID', 'AT', '3R',
            'ISSUE DATE', 'GOVERNMENT OF INDIA', 'UNIQUE IDENTIFICATION',
            'INFORMATION', 'AUTHENTICATION', 'DATE:'
        ]
        
        if text.upper() in [fp.upper() for fp in false_positives]:
            return False
        
        # Should contain alphabetic characters
        if not any(c.isalpha() for c in text):
            return False
        
        # Should not be only numbers or dates
        invalid_patterns = [
            r'^\d+$',  # Only numbers
            r'^\d+/\d+/\d+$',  # Date pattern
            r'^[^A-Za-z]+$',  # No letters at all
        ]
        
        for pattern in invalid_patterns:
            if re.match(pattern, text):
                return False
        
        # Should have reasonable length for a name
        if len(text) > 50:
            return False
            
        return True

    def looks_like_person_name(self, text):
        """
        Additional check for person name patterns
        """
        # Common Indian name patterns - two or more words with capital letters
        if re.match(r'^[A-Z][a-z]+(\s+[A-Z][a-z]+)+$', text):
            return True
        
        # Single word names that are reasonable
        if re.match(r'^[A-Z][a-z]{2,}$', text) and len(text) < 20:
            return True
            
        return False

    def should_stop_address_capture(self, line):
        """Check if we should stop capturing address lines"""
        stop_conditions = [
            re.search(r'\d{4}\s?\d{4}\s?\d{4}', line),
            re.search(r'DOB', line, re.IGNORECASE),
            re.search(r'MALE|FEMALE', line, re.IGNORECASE),
            re.search(r'VID', line, re.IGNORECASE),
            re.search(r'^\d{6}$', line),
            len(line) < 3,
        ]
        return any(stop_conditions)

    def extract_offer_details(self, text):
        """Extract offer letter details"""
        details = {}
        
        designation_match = re.search(r'Designation[:\s]*([^\n]+)', text, re.IGNORECASE)
        if designation_match:
            details['Designation'] = designation_match.group(1).strip()
            
        date_match = re.search(r'Start Date[:\s]*([^\n]+)', text, re.IGNORECASE)
        if date_match:
            details['Start Date'] = date_match.group(1).strip()
            
        manager_match = re.search(r'Reporting Manager[:\s]*([^\n]+)', text, re.IGNORECASE)
        if manager_match:
            details['Reporting Manager'] = manager_match.group(1).strip()
            
        return details

    def print_results(self, details):
        """Print formatted results - CLEANER VERSION"""
        if details:
            print("\n✅ EXTRACTED INFORMATION:")
            print("-" * 40)
            
            # Handle PAN card output specially for cleaner format
            if 'PAN Card Type' in details:
                print(f"  PAN Card Type: {details['PAN Card Type']}")
                
                # PAN Number with verification status
                pan_number = details.get('PAN Number', 'Not Found')
                is_valid = details.get('PAN Validation', False)
                verification_status = "✅ Verified" if is_valid else "❌ Invalid"
                print(f"  PAN Number: {pan_number} {verification_status}")
                
                # Name
                if 'Name' in details:
                    print(f"  Name: {details['Name']}")
                
                # Father's Name - FIXED: Use different approach to avoid backslash in f-string
                fathers_name_key = "Father's Name"
                if fathers_name_key in details:
                    print(f"  Father's Name: {details[fathers_name_key]}")
                
                # Date of Birth
                if 'Date of Birth' in details:
                    print(f"  Date of Birth: {details['Date of Birth']}")
            
            # Handle Aadhaar and other documents
            else:
                for key, value in details.items():
                    if key == 'Address Components' and value:
                        print(f"  Address Components:")
                        for comp_key, comp_value in value.items():
                            if comp_value and comp_value != "Not Available":
                                print(f"    • {comp_key.replace('_', ' ').title()}: {comp_value}")
                    else:
                        if value and value != "Not Available":
                            print(f"  {key}: {value}")
            
            print("-" * 40)
        else:
            print("❌ No information could be extracted")

    def save_combined_results(self, folder_path="documents"):
        """Save all results to a combined text file with cleaner format"""
        if not self.results:
            print("❌ No results to save")
            return
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"ocr_results_{timestamp}.txt"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("OCR DOCUMENT PROCESSING RESULTS\n")
            f.write("=" * 80 + "\n")
            f.write(f"Processing Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Documents Processed: {len(self.results)}\n")
            f.write("=" * 80 + "\n\n")
            
            for i, result in enumerate(self.results, 1):
                f.write(f"DOCUMENT {i}: {result['file_name']}\n")
                f.write("-" * 60 + "\n")
                f.write(f"File Type: {result['file_type']}\n")
                f.write(f"Document Type: {result['document_type']}\n")
                f.write(f"Processing Time: {result['processing_time']}\n")
                f.write("\nEXTRACTED DETAILS:\n")
                
                if result['details']:
                    # Special handling for PAN cards for cleaner output
                    if result['document_type'] == "PAN" and 'PAN Card Type' in result['details']:
                        details = result['details']
                        f.write(f"  PAN Card Type: {details['PAN Card Type']}\n")
                        
                        # PAN Number with verification status
                        pan_number = details.get('PAN Number', 'Not Found')
                        is_valid = details.get('PAN Validation', False)
                        verification_status = "✅ Verified" if is_valid else "❌ Invalid"
                        f.write(f"  PAN Number: {pan_number} {verification_status}\n")
                        
                        # Name
                        if 'Name' in details and details['Name']:
                            f.write(f"  Name: {details['Name']}\n")
                        
                        # Father's Name - FIXED: Use different approach
                        fathers_name_key = "Father's Name"
                        if fathers_name_key in details and details[fathers_name_key]:
                            f.write(f"  Father's Name: {details[fathers_name_key]}\n")
                        
                        # Date of Birth
                        if 'Date of Birth' in details and details['Date of Birth']:
                            f.write(f"  Date of Birth: {details['Date of Birth']}\n")
                    
                    # Handle Aadhaar cards
                    elif result['document_type'] == "AADHAAR":
                        details = result['details']
                        f.write(f"  Aadhaar Type: {details.get('Aadhaar Type', 'Unknown')}\n")
                        
                        if 'Aadhaar Number' in details:
                            f.write(f"  Aadhaar Number: {details['Aadhaar Number']}\n")
                        
                        if 'Name' in details:
                            f.write(f"  Name: {details['Name']}\n")
                            
                        if 'Date of Birth' in details:
                            f.write(f"  Date of Birth: {details['Date of Birth']}\n")
                            
                        if 'Gender' in details:
                            f.write(f"  Gender: {details['Gender']}\n")
                            
                        if 'Address' in details and details['Address'] != "Not Available in New Small Card":
                            f.write(f"  Address: {details['Address']}\n")
                            
                        if 'Address Components' in details and details['Address Components']:
                            f.write(f"  Address Components:\n")
                            for comp_key, comp_value in details['Address Components'].items():
                                if comp_value and comp_value != "Not Available":
                                    f.write(f"    - {comp_key.replace('_', ' ').title()}: {comp_value}\n")
                    
                    # Handle offer letters
                    elif result['document_type'] == "OFFER_LETTER":
                        details = result['details']
                        for key, value in details.items():
                            if value:
                                f.write(f"  {key}: {value}\n")
                    
                    # Handle other document types
                    else:
                        for key, value in result['details'].items():
                            if key == 'Address Components' and value:
                                f.write(f"  • Address Components:\n")
                                for comp_key, comp_value in value.items():
                                    if comp_value and comp_value != "Not Available":
                                        f.write(f"    - {comp_key.replace('_', ' ').title()}: {comp_value}\n")
                            else:
                                if value and value != "Not Available":
                                    f.write(f"  • {key}: {value}\n")
                else:
                    f.write("  No specific details extracted\n")
                    
                f.write("\nRAW OCR TEXT:\n")
                f.write("-" * 40 + "\n")
                f.write(result['raw_text'][:500])
                if len(result['raw_text']) > 500:
                    f.write("\n... [TEXT TRUNCATED]")
                f.write("\n" + "=" * 80 + "\n\n")
                
            f.write("SUMMARY\n")
            f.write("-" * 40 + "\n")
            doc_types = {}
            for result in self.results:
                doc_type = result['document_type']
                doc_types[doc_type] = doc_types.get(doc_type, 0) + 1
                
            for doc_type, count in doc_types.items():
                f.write(f"{doc_type}: {count} document(s)\n")
                
            f.write(f"\nResults saved to: {output_file}\n")
        
        print(f"\n💾 Combined results saved to: {output_file}")
        return output_file

def process_folder(folder_path="documents"):
    """Process all documents in a folder and save combined results"""
    processor = DocumentProcessor()
    
    folder = Path(folder_path)
    if not folder.exists():
        print(f"📁 Creating folder: {folder_path}")
        folder.mkdir()
        print("👉 Please add your documents (PNG, JPG, PDF) to the 'documents' folder and run again")
        return
    
    supported_files = list(folder.glob("*.png")) + list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) + list(folder.glob("*.pdf"))
    
    if not supported_files:
        print("❌ No supported files found in 'documents' folder")
        print("📝 Supported formats: PNG, JPG, JPEG, PDF")
        return
    
    print(f"🚀 Found {len(supported_files)} documents to process")
    print("=" * 60)
    
    for file_path in supported_files:
        if file_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
            processor.process_image(str(file_path))
        elif file_path.suffix.lower() == '.pdf':
            processor.process_pdf(str(file_path))
    
    output_file = processor.save_combined_results(folder_path)
    
    print(f"\n🎉 Processing complete!")
    print(f"✅ Successfully processed {len(processor.results)} documents")
    print(f"📄 Results saved to: {output_file}")
    
    return processor.results

# Run the processor
if __name__ == "__main__":
    print("""
    🖥️  macOS OCR Document Processor
    ================================
    
    Supported Documents:
    • PAN Cards (Type A - New & Type B - Old)
    • Aadhaar Cards (Type A - Long & Type B - Small)  
    • Offer Letters
    
    Place your documents in the 'documents' folder and run this script.
    """)
    process_folder()