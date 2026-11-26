
import hashlib
from io import BytesIO
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

import streamlit as st
import ollama
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from app.embeddings.ollama_embedder import OllamaEmbedder


# ---------------- Settings ----------------

st.set_page_config(
    page_title="Chat with PDF",
    page_icon="📄",
    layout="wide",
)

EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"
VECTOR_SIZE = 768
COLLECTION = "knowledge_chunks"
STORAGE_PATH = "storage/qdrant"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# ---------------- Resources ----------------

@st.cache_resource
def get_resources():
    client = QdrantClient(path=STORAGE_PATH)
    embedder = OllamaEmbedder(model=EMBEDDING_MODEL)
    return client, embedder


def get_collection(client, collection_name):
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )


# ---------------- PDF processing ----------------

def split_text(text):
    text = " ".join(text.split())
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - CHUNK_OVERLAP

    return chunks


def index_pdf(uploaded_file, client, embedder):
    filename = Path(uploaded_file.name).name
    pdf_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Use a separate collection for each uploaded PDF.
    # This keeps documents isolated and avoids deleting other PDFs.
    collection_name = "pdf_" + file_hash[:24]

    reader = PdfReader(BytesIO(pdf_bytes))
    chunks = []
    payloads = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        for chunk_index, chunk in enumerate(split_text(text)):
            chunks.append(chunk)
            payloads.append({
                "text": chunk,
                "source": filename,
                "page": page_number,
                "chunk_index": chunk_index,
                "document_hash": file_hash,
            })

    if not chunks:
        raise ValueError(
            "No readable text found. If this is a scanned PDF, "
            "upload an OCR-processed version."
        )

    # Create embeddings in batches.
    embeddings = embedder.embed_texts(chunks)

    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    if any(len(vector) != VECTOR_SIZE for vector in embeddings):
        raise ValueError("Expected 768-dimensional embeddings.")

    get_collection(client, collection_name)

    points = []

    for payload, vector in zip(payloads, embeddings):
        point_key = (
            f"{file_hash}:{payload['page']}:{payload['chunk_index']}"
        )

        points.append(
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, point_key)),
                vector=vector,
                payload=payload,
            )
        )

    client.upsert(
        collection_name=collection_name,
        points=points,
        wait=True,
    )

    return {
        "name": filename,
        "hash": file_hash,
        "collection": collection_name,
        "chunks": len(chunks),
    }


# ---------------- Question answering ----------------

def answer_question(question, document, client, embedder):
    query_vector = embedder.embed_query(question)

    result = client.query_points(
        collection_name=document["collection"],
        query=query_vector,
        limit=4,
        with_payload=True,
    )

    matches = result.points

    if not matches:
        return "I couldn't find relevant information in this PDF.", []

    context = "\n\n".join(
        (
            f"Page {point.payload.get('page', '?')}:\n"
            f"{point.payload.get('text', '')}"
        )
        for point in matches
        if point.payload
    )

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the provided "
                    "PDF context. If the answer is not in the context, "
                    "say you could not find it in this PDF. Do not invent "
                    "facts. Cite page numbers when possible."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"PDF context:\n{context}\n\n"
                    f"Question: {question}"
                ),
            },
        ],
    )

    sources = [
        {
            "page": point.payload.get("page", "?"),
            "text": point.payload.get("text", ""),
            "score": point.score,
        }
        for point in matches
        if point.payload
    ]

    return response["message"]["content"], sources


# ---------------- Streamlit UI ----------------

st.title("📄 Chat with your PDF")
st.write("Upload a document, process it, and ask questions in plain English.")

with st.sidebar:
    st.header("1. Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        accept_multiple_files=False,
    )

    if st.button(
        "Process PDF",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    ):
        try:
            client, embedder = get_resources()

            with st.spinner("Reading PDF and creating embeddings..."):
                document = index_pdf(uploaded_file, client, embedder)

            st.session_state.document = document
            st.session_state.messages = []

            st.success(
                f"Ready to chat! Indexed {document['chunks']} chunks."
            )

        except Exception as exc:
            st.error(f"Could not process PDF: {exc}")

    if st.session_state.get("document"):
        st.divider()
        st.subheader("Current document")
        st.write(st.session_state.document["name"])
        st.caption(
            f"{st.session_state.document['chunks']} chunks indexed"
        )

document = st.session_state.get("document")

if not document:
    st.info("Upload a PDF in the sidebar and click **Process PDF** to begin.")
else:
    st.subheader(f"Chatting with: {document['name']}")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("View PDF references"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**Page {source['page']}** · "
                            f"Similarity: {source['score']:.3f}"
                        )
                        st.write(source["text"])

    question = st.chat_input("Ask a question about this PDF...")

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                client, embedder = get_resources()

                with st.spinner("Searching PDF and preparing answer..."):
                    answer, sources = answer_question(
                        question,
                        document,
                        client,
                        embedder,
                    )

                st.markdown(answer)

                if sources:
                    with st.expander("View PDF references"):
                        for source in sources:
                            st.markdown(
                                f"**Page {source['page']}** · "
                                f"Similarity: {source['score']:.3f}"
                            )
                            st.write(source["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as exc:
                st.error(f"Could not answer question: {exc}")

