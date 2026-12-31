from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi import UploadFile, File, HTTPException
from pydantic import BaseModel
import json
import uuid
import shutil
from pathlib import Path
from ingestion import extract_text_from_pdf, chunk_document
from embedding import generate_embeddings
# from generation import generate_answer  # Local Ollama generation
from generation import generate_answer_gemini
from retrival import retrive_chunk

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


class ChatRequest(BaseModel):
    document_id: str
    question: str


@app.post("/chat")
def chat(request: ChatRequest):

    doc_id = request.document_id
    question = request.question

    try:
        doc_id = str(uuid.UUID(doc_id))
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid document ID."
        )

    doc_dir = DATA_DIR / doc_id

    if not doc_dir.is_dir():
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    chunks = retrive_chunk(question, doc_dir)
    try:
        # answer = generate_answer(question, chunks)
        answer = generate_answer_gemini(question, chunks)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "document_id": doc_id,
        "answer": answer
    }
