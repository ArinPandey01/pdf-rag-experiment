from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi import UploadFile, File
import uuid
import shutil
from pathlib import Path
from ingestion import extract_text_from_pdf

app = FastAPI()
documents = {}

templates = Jinja2Templates(directory="templates")

@app.get("/")
def home(request: Request):
	return templates.TemplateResponse(
            request=request,
            name="index.html"
    )




@app.post("/upload")
def upload_file(file: UploadFile = File(...)):

    doc_id = str(uuid.uuid4())

    pdf_dir = Path(f"data/{doc_id}")
    pdf_dir.mkdir(parents=True, exist_ok=True)

    file_path = pdf_dir / "original.pdf"

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    output_path = pdf_dir / "extracted_text.txt"
    extract_text_from_pdf(file_path, output_path)

    documents[doc_id] = {
        "filename": file.filename,
        "path": str(file_path),
        "chunks": [],
        "embeddings": []
    }

    return {
        "document_id": doc_id,
        "filename": file.filename,
        "status": "success"
    }