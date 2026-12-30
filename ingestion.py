import pymupdf

def extract_text_from_pdf(file_path, output_path):

    with pymupdf.open(file_path) as doc:
        with open(output_path, "w", encoding="utf-8") as out:

            for page in doc:
                text = page.get_text()
                out.write(text)
                out.write("\n\f\n")