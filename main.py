from fastapi import FastAPI, UploadFile, File, HTTPException
from document_process import DocumentProcessor
import tempfile
import os
from pathlib import Path

app = FastAPI(title="OCR Document Processor", version="1.0.0")

# Initialize the document processor
processor = DocumentProcessor()

@app.get("/")
async def root():
    return {"message": "OCR Document Processor API", "status": "running"}

@app.post("/process-document/")
async def process_document(file: UploadFile = File(...)):
    """Process uploaded document (PAN, Aadhaar, or Offer Letter)"""
    
    # Check file type
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.pdf')):
        raise HTTPException(status_code=400, detail="Unsupported file type. Use PNG, JPG, JPEG, or PDF")
    
    # Save uploaded file temporarily
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        # Process the document
        if suffix.lower() in ['.png', '.jpg', '.jpeg']:
            result = processor.process_image(tmp_path)
        else:
            raise HTTPException(status_code=400, detail="PDF processing not implemented in this version")
        
        return {
            "filename": file.filename,
            "document_type": result.get("document_type"),
            "extracted_details": result.get("details"),
            "status": "success"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
    
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "OCR Document Processor"}