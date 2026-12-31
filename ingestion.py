import pymupdf
import json
from pathlib import Path


def extract_text_from_pdf(file_path, output_path):
    try:
        doc = pymupdf.open(file_path)
    except pymupdf.FileDataError as exc:
        raise ValueError("The file is empty or damaged.") from exc

    with doc:
        if not doc.is_pdf:
            raise ValueError("The uploaded file is not a PDF.")
        if doc.needs_pass:
            raise ValueError("Please upload a PDF without password protection.")

        with open(output_path, "w", encoding="utf-8") as out:
            for page in doc:
                try:
                    text = page.get_text()
                except RuntimeError as exc:
                    raise ValueError("A page in this PDF could not be read.") from exc
                out.write(text)
                out.write("\n\f\n")


def chunk_document(file_path):
    #to be improved later for handling bigger files.
    output_path=Path(file_path).parent / "chunks.json"
    with open(file_path, "r",encoding="utf-8") as f:
        content=f.read()
    chunks = chunk_text(content)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks,f,indent=2,ensure_ascii=False)

    return chunks


def chunk_text(text, chunk_size=100, chunk_overlap=25):
    if type(chunk_size) is not int:
        raise ValueError("Chunk size must be an integer.")
    if chunk_size <= 0:
        raise ValueError("Chunk size must be at least 1 word.")

    if type(chunk_overlap) is not int:
        raise ValueError("Chunk overlap must be an integer.")
    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - chunk_overlap):

        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

        if i + chunk_size >= len(words):
            break

    return chunks
