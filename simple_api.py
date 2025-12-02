from fastapi import FastAPI, UploadFile, File, HTTPException, Form
import tempfile
import os
from pathlib import Path
from document_process import DocumentProcessor
from text_extractor import TextExtractor
from schemas import DocumentProcessingResponse, DocumentTypeEnum, ErrorResponse
# from hybrid_processor import HybridProcessor

app = FastAPI(title="Simple OCR API", version="1.0.0")

# Initialize processors
processor = DocumentProcessor()
text_extractor = TextExtractor()
# hybrid_processor = HybridProcessor()


@app.get("/")
async def root():
    return {
        "message": "Document Processing API", 
        "status": "running",
        "endpoints": {
            "/process-document/": "OCR for images (PNG, JPG, JPEG)",
            "/extract-text/": "Text extraction from documents (PDF, Word, HTML, etc.)",
            "/process-hybrid/": "Extract text + save embedded images (PDF with images) - supports user_id parameter"
        }
    }

@app.post("/process-document/")
async def process_document(file: UploadFile = File(...)):
    """Process uploaded document"""
    
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Only PNG, JPG, JPEG supported")
    
    # Create uploads directory if it doesn't exist
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Save file permanently
    file_path = uploads_dir / file.filename
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    try:
        result = processor.process_image(str(file_path))
        return {
            "filename": file.filename,
            "file_path": str(file_path),
            "document_type": result.get("document_type"),
            "details": result.get("details"),
            "raw_text": result.get("raw_text"),
            "status": "success"
        }
    
    except Exception as e:
        # If processing fails, optionally delete the file
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.post("/extract-text/")
async def extract_text(file: UploadFile = File(...)):
    """Extract text from uploaded document (PDF, Word, HTML, etc.)"""
    
    # Create uploads directory if it doesn't exist
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Save file
    file_path = uploads_dir / file.filename
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    try:
        result = text_extractor.process_file(str(file_path))
        if not result:
            raise HTTPException(status_code=400, detail="Could not extract text from file")
            
        return {
            "filename": file.filename,
            "file_type": result.get("file_type"),
            "raw_text": result.get("raw_text"),
            "cleaned_text": result.get("cleaned_text"),
            "metadata": result.get("metadata"),
            "status": "success"
        }
    
    except Exception as e:
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"Text extraction error: {str(e)}")

# @app.post("/process-hybrid/")
# async def process_hybrid(file: UploadFile = File(...), user_id: str = Form(None)):
#     """Process document with text extraction and save embedded images"""
    
#     # Create uploads directory
#     uploads_dir = Path("uploads")
#     uploads_dir.mkdir(exist_ok=True)
    
#     # Save file
#     file_path = uploads_dir / file.filename
#     with open(file_path, "wb") as f:
#         content = await file.read()
#         f.write(content)
    
#     try:
#         result = hybrid_processor.process_document_with_images(str(file_path), user_id)
        
#         return {
#             "filename": file.filename,
#             "user_id": user_id or "anonymous",
#             "text_content": result.get("text_content"),
#             "images_found": result.get("images_found", []),
#             "image_count": result.get("image_count", 0),
#             "status": "success"
#         }
    
#     except Exception as e:
#         if file_path.exists():
#             file_path.unlink()
#         raise HTTPException(status_code=500, detail=f"Hybrid processing error: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}