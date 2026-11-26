# PDF Chat

Upload a PDF and ask questions about its contents. The Streamlit app retrieves passages from the selected document and displays the source text and page numbers alongside the answer.

## Requirements

- Python 3.14
- [uv](https://docs.astral.sh/uv/getting-started/installation/) to install the project's Python dependencies
- [Ollama](https://ollama.com/download) running locally with the models below

## Run locally

Open the cloned repository in a terminal. Start Ollama, then run these setup commands:

```sh
uv sync --locked
ollama pull nomic-embed-text
ollama pull llama3.2
```

Launch the app:

```sh
uv run streamlit run streamlit2_app.py
```

Open the local URL printed in the terminal. Choose a PDF, click **Process PDF**, and ask a question. Expand **View PDF references** to see which passages were retrieved. Image-only scans need OCR before upload.

## How it works

The app extracts text page by page with pypdf. It splits each page into overlapping chunks and uses Ollama's `nomic-embed-text` model to generate embeddings. Qdrant saves the vectors, passage text, and page numbers in a collection specific to the PDF under `storage/qdrant/`.

For each question, the app retrieves up to four passages from that collection and sends them with the question to `llama3.2`. Chat history is displayed in the interface. Each model request uses the current question and the retrieved passages.

## Configuration

The app runs locally without an API key. The optional `.env.example` includes fields for Grok, Ollama, and Chroma. The current Streamlit app uses Ollama and local Qdrant and does not read this template. Selecting Grok or changing the Chroma path in a copied `.env` file has no effect on the running app.
