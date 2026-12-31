from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi import UploadFile, File, HTTPException
import json
import uuid
import shutil
from pathlib import Path
from ingestion import extract_text_from_pdf, chunk_document
from embedding import generate_embeddings

app = FastAPI()
DATA_DIR = Path("data")

templates = Jinja2Templates(directory="templates")

@app.get("/")
def home(request: Request):
	return templates.TemplateResponse(
            request=request,
            name="index.html"
    )




@app.post("/upload")
def upload_file(file: UploadFile = File(...)):
    # Check the filename first. The extractor verifies the actual file contents.
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Please upload a PDF file.")

    doc_id = str(uuid.uuid4())
    pdf_dir = DATA_DIR / doc_id
    pdf_dir.mkdir(parents=True)

    file_path = pdf_dir / "original.pdf"
    with file_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    output_path = pdf_dir / "extracted_text.txt"
    try:
        extract_text_from_pdf(file_path, output_path)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    chunks = chunk_document(output_path)
    if not chunks:
        raise HTTPException(status_code=422, detail="This PDF has no extractable text.")

    embeddings = generate_embeddings(chunks, pdf_dir / "embeddings.json")

    metadata = {
        "document_id": doc_id,
        "filename": file.filename,
        "status": "success",
        "chunk_count": len(chunks),
    }
    with (pdf_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata
