# PDF RAG Experiment

This is a small FastAPI app built for the purpose of introducing FASTAPI and RAG. 

## What it does

It takes a pdf as input and then answers questions from it.

## How it works

1. You upload a pdf on the landing page. The app reads the PDF using `pymupdf` and extracts text from it.
2. Then the extracted text is fetched and broken into chunks of a fixed `ChunkLength` and fixed `ChunkOverlap`.
3. Each of these chunks are then changed into embedding using `all-minilm` model running locally through Ollama. These embeddings are saved as well.
4. When you ask a question, the app makes embedding for that question as well and uses mathematical relaton between the question embedding and saved embedding to find closest chunks in the pdf files.
5. The app sends your question and up to fixed number of matching passages to Gemini API ( or locally available model, though not used due to bad machine specification) and asks it to answer using those passages.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/download), and get a [Gemini API key](https://aistudio.google.com/api-keys). The project uses Python 3.14.

1. Clone this repository and open a terminal in the project directory.
2. If Ollama is already running, skip this step. Otherwise, start it in a separate terminal and leave it running.

   ```sh
   ollama serve
   ```

3. Download the embedding model and install the Python dependencies.

   ```sh
   ollama pull all-minilm
   uv sync --locked
   ```

4. Set `GEMINI_API_KEY` in the terminal where you'll start the app. In Zsh, this prompts for the key without displaying it.

   ```zsh
   read -rs 'GEMINI_API_KEY?Gemini API key: '
   export GEMINI_API_KEY
   ```

5. Start the server from the same terminal.

   ```sh
   uv run uvicorn main:app
   ```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000), upload a PDF with selectable text, and try asking a question whose answer you can check in the document.
