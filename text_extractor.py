import re
from pathlib import Path
from datetime import datetime
import mimetypes

# PDF processing
try:
    import PyPDF2
    import fitz  # PyMuPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# Word processing
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

# HTML processing
try:
    from bs4 import BeautifulSoup
    HTML_AVAILABLE = True
except ImportError:
    HTML_AVAILABLE = False

class TextExtractor:
    def __init__(self):
        self.results = []
        print("🔧 Text Extractor Initialized")
        self._check_dependencies()
        
    def _check_dependencies(self):
        """Check available dependencies"""
        print(f"📦 PDF Support: {'✅' if PDF_AVAILABLE else '❌'}")
        print(f"📦 Word Support: {'✅' if DOCX_AVAILABLE else '❌'}")
        print(f"📦 HTML Support: {'✅' if HTML_AVAILABLE else '❌'}")
        
    def process_file(self, file_path):
        """Process any supported file type"""
        file_path = Path(file_path)
        print(f"\n📄 Processing: {file_path.name}")
        
        if not file_path.exists():
            print(f"❌ File not found: {file_path}")
            return None
            
        try:
            # Detect file type
            file_type = self.detect_file_type(file_path)
            print(f"📋 File Type: {file_type}")
            
            # Extract text based on file type
            raw_text = self.extract_text_by_type(file_path, file_type)
            
            if not raw_text:
                print("❌ No text extracted")
                return None
                
            print(f"📄 Raw Text Preview:\n{raw_text[:200]}...")
            
            # Clean and process text
            cleaned_text = self.clean_text(raw_text)
            
            # Extract metadata
            metadata = self.extract_metadata(file_path, raw_text)
            
            result_data = {
                'file_name': file_path.name,
                'file_type': file_type,
                'file_size': file_path.stat().st_size,
                'raw_text': raw_text,
                'cleaned_text': cleaned_text,
                'metadata': metadata,
                'processing_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            self.results.append(result_data)
            self.print_results(result_data)
            return result_data
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            return None
    
    def detect_file_type(self, file_path):
        """Detect file type from extension and MIME type"""
        suffix = file_path.suffix.lower()
        mime_type, _ = mimetypes.guess_type(str(file_path))
        
        if suffix == '.pdf':
            return 'PDF'
        elif suffix in ['.docx', '.doc']:
            return 'WORD'
        elif suffix in ['.html', '.htm']:
            return 'HTML'
        elif suffix == '.txt':
            return 'TEXT'
        elif suffix in ['.xml']:
            return 'XML'
        elif mime_type and mime_type.startswith('text/'):
            return 'TEXT'
        else:
            return 'UNKNOWN'
    
    def extract_text_by_type(self, file_path, file_type):
        """Extract text based on file type"""
        if file_type == 'PDF':
            return self.extract_pdf_text(file_path)
        elif file_type == 'WORD':
            return self.extract_word_text(file_path)
        elif file_type == 'HTML':
            return self.extract_html_text(file_path)
        elif file_type in ['TEXT', 'XML']:
            return self.extract_plain_text(file_path)
        else:
            return self.extract_plain_text(file_path)  # Fallback
    
    def extract_pdf_text(self, file_path):
        """Extract text from PDF files"""
        if not PDF_AVAILABLE:
            print("❌ PDF libraries not available")
            return None
            
        text = ""
        
        # Try PyMuPDF first (better for complex PDFs)
        try:
            doc = fitz.open(str(file_path))
            for page in doc:
                text += page.get_text()
            doc.close()
            return text
        except:
            pass
        
        # Fallback to PyPDF2
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page in reader.pages:
                    text += page.extract_text()
            return text
        except Exception as e:
            print(f"❌ PDF extraction failed: {e}")
            return None
    
    def extract_word_text(self, file_path):
        """Extract text from Word documents"""
        if not DOCX_AVAILABLE:
            print("❌ Word library not available")
            return None
            
        try:
            doc = Document(file_path)
            text = []
            for paragraph in doc.paragraphs:
                text.append(paragraph.text)
            return '\n'.join(text)
        except Exception as e:
            print(f"❌ Word extraction failed: {e}")
            return None
    
    def extract_html_text(self, file_path):
        """Extract text from HTML files"""
        if not HTML_AVAILABLE:
            print("❌ HTML library not available")
            return None
            
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                soup = BeautifulSoup(file.read(), 'html.parser')
                return soup.get_text(separator='\n', strip=True)
        except Exception as e:
            print(f"❌ HTML extraction failed: {e}")
            return None
    
    def extract_plain_text(self, file_path):
        """Extract text from plain text files"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    return file.read()
            except Exception as e:
                print(f"❌ Text extraction failed: {e}")
                return None
    
    def clean_text(self, text):
        """Clean extracted text"""
        if not text:
            return ""
        
        # Remove control characters
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f]', '', text)
        
        # Normalize line breaks - remove single line breaks within paragraphs
        text = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
        
        # Reduce multiple line breaks to double line breaks
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove multiple spaces
        text = re.sub(r' {2,}', ' ', text)
        
        # Remove spaces before punctuation
        text = re.sub(r'\s+([.,;:!?])', r'\1', text)
        
        # Clean up spacing around line breaks
        text = re.sub(r' *\n *', '\n', text)
        
        return text.strip()
    
    def extract_metadata(self, file_path, text):
        """Extract basic metadata from text"""
        metadata = {
            'word_count': len(text.split()) if text else 0,
            'character_count': len(text) if text else 0,
            'line_count': len(text.splitlines()) if text else 0,
            'file_extension': file_path.suffix.lower(),
            'encoding_detected': 'utf-8'  # Simplified
        }
        
        # Extract emails
        emails = re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text) if text else []
        metadata['emails_found'] = len(emails)
        
        # Extract phone numbers (basic pattern)
        phones = re.findall(r'\b\d{10,}\b', text) if text else []
        metadata['phone_numbers_found'] = len(phones)
        
        return metadata
    
    def print_results(self, result_data):
        """Print extraction results"""
        print(f"\n📊 Extraction Results:")
        print(f"   File: {result_data['file_name']}")
        print(f"   Type: {result_data['file_type']}")
        print(f"   Size: {result_data['file_size']} bytes")
        print(f"   Words: {result_data['metadata']['word_count']}")
        print(f"   Characters: {result_data['metadata']['character_count']}")
        print(f"   Lines: {result_data['metadata']['line_count']}")
        print(f"   Emails found: {result_data['metadata']['emails_found']}")
        print(f"   Phone numbers found: {result_data['metadata']['phone_numbers_found']}")
    
    def process_batch(self, file_paths):
        """Process multiple files"""
        results = []
        for file_path in file_paths:
            result = self.process_file(file_path)
            if result:
                results.append(result)
        return results
    
    def save_results(self, output_path):
        """Save results to file"""
        import json
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"💾 Results saved to: {output_path}")

# Example usage
if __name__ == "__main__":
    extractor = TextExtractor()
    
    # Process a single file
    # result = extractor.process_file("sample.pdf")
    
    # Process multiple files
    # files = ["doc1.pdf", "doc2.docx", "page.html"]
    # results = extractor.process_batch(files)
    
    # Save results
    # extractor.save_results("extraction_results.json")