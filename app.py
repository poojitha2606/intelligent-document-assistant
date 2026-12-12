import streamlit as st
import json
import faiss
import numpy as np
import pandas as pd
import io
import re
from PyPDF2 import PdfReader
from pptx import Presentation
from docx import Document
from sentence_transformers import SentenceTransformer
from google import genai 

st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI-Based Intelligent Document Assistant")
st.caption("Upload documents and ask questions using RAG + Gemini AI")

#  LOAD API KEY 
try:
    client = genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"]
    )
except Exception:
    st.error("Gemini API key is not configured. Add it in Streamlit Secrets.")
    st.stop()

#  LOAD MODEL 

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model = load_embedding_model()

# LOAD SAVED KNOWLEDGE BASE 

@st.cache_resource
def load_knowledge_base():
    with open("multi_chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    with open("multi_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    index = faiss.read_index("multi_index.faiss")

    return chunks, metadata, index

try:
    base_chunks, base_metadata, base_index = load_knowledge_base()
except Exception as e:
    st.error(f"Could not load knowledge base: {e}")
    st.stop()

#  DOCUMENT EXTRACTION 

def extract_document(uploaded_file):

    filename = uploaded_file.name
    extension = filename.lower().split(".")[-1]
    extracted = []

    if extension == "pdf":

        reader = PdfReader(uploaded_file)

        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            if text.strip():
                extracted.append({
                    "text": text,
                    "source_file": filename,
                    "file_type": "PDF",
                    "location": f"Page {page_num}"
                })

    elif extension == "pptx":

        presentation = Presentation(uploaded_file)

        for slide_num, slide in enumerate(
            presentation.slides, start=1
        ):
            text = []

            for shape in slide.shapes:
                if shape.has_text_frame:
                    text.append(shape.text)

                if shape.has_table:
                    for row in shape.table.rows:
                        text.append(
                            " | ".join(cell.text for cell in row.cells)
                        )

            slide_text = "\n".join(text)

            if slide_text.strip():
                extracted.append({
                    "text": slide_text,
                    "source_file": filename,
                    "file_type": "PPTX",
                    "location": f"Slide {slide_num}"
                })

    elif extension == "docx":

        document = Document(uploaded_file)

        text = [p.text for p in document.paragraphs]

        for table in document.tables:
            for row in table.rows:
                text.append(
                    " | ".join(cell.text for cell in row.cells)
                )

        content = "\n".join(text)

        if content.strip():
            extracted.append({
                "text": content,
                "source_file": filename,
                "file_type": "DOCX",
                "location": "Document"
            })

    elif extension in ["xlsx", "xls"]:

        excel_file = pd.ExcelFile(uploaded_file)

        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(
                excel_file,
                sheet_name=sheet_name
            )

            content = df.to_string(index=False)

            if content.strip():
                extracted.append({
                    "text": content,
                    "source_file": filename,
                    "file_type": "Excel",
                    "location": f"Sheet: {sheet_name}"
                })

    elif extension == "csv":

        df = pd.read_csv(uploaded_file)
        content = df.to_string(index=False)

        if content.strip():
            extracted.append({
                "text": content,
                "source_file": filename,
                "file_type": "CSV",
                "location": "CSV data"
            })

    return extracted


#  TEXT CHUNKING

def split_text(text, chunk_size=500, overlap=50):

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


#  SIDEBAR 

st.sidebar.header("📂 Document Upload")

uploaded_files = st.sidebar.file_uploader(
    "Upload your documents",
    type=["pdf", "pptx", "docx", "xlsx", "xls", "csv"],
    accept_multiple_files=True
)

if st.sidebar.button("Process Documents"):
    if uploaded_files:
        with st.spinner("Processing documents..."):
            new_chunks = []
            new_metadata = []
            for uploaded_file in uploaded_files:
                sections = extract_document(uploaded_file)
                st.write("Extracted:", uploaded_file.name, len(sections))
                for section in sections:
                    pieces = split_text(section["text"])
                    for piece in pieces:
                        new_chunks.append(piece)
                        new_metadata.append({
                            "source_file": section["source_file"],
                            "file_type": section["file_type"],
                            "location": section["location"]
                        })
            if new_chunks:
                new_embeddings = embedding_model.encode(
                    new_chunks,
                    convert_to_numpy=True,
                    show_progress_bar=False
                 )

                new_embeddings = np.asarray(
                    new_embeddings
                ).astype("float32")
                st.write("Embeddings completed:", len(new_embeddings))
                st.session_state.upload_chunks = new_chunks
                st.session_state.upload_metadata = new_metadata
                st.session_state.upload_embeddings = new_embeddings

                st.success(
                    f"Processed {len(uploaded_files)} document(s) "
                    f"into {len(new_chunks)} chunks."
                )

            else:
                st.warning("No readable text found in the uploaded documents.")

    else:
        st.warning("Please upload at least one document.")


#  BUILD SEARCH INDEX 
all_chunks = st.session_state.get("upload_chunks", [])
all_metadata = st.session_state.get("upload_metadata", [])

if all_chunks:
    combined_index = faiss.IndexFlatL2(base_index.d)

    embeddings = embedding_model.encode(
        all_chunks,
        convert_to_numpy=True,
        show_progress_bar=False
    ).astype("float32")

    combined_index.add(embeddings)
else:
    combined_index = faiss.IndexFlatL2(base_index.d)

# DOCUMENT VERIFICATION & SEARCH

def find_exact_term(term, chunks, metadata):
    results = []
    seen = set()

    term = term.strip()

    if not term:
        return results

    pattern = re.compile(
        r"(?<!\w)" + re.escape(term) + r"(?!\w)",
        re.IGNORECASE
    )

    for chunk, meta in zip(chunks, metadata):
        if pattern.search(chunk):
            key = (
                meta.get("source_file", "Unknown file"),
                meta.get("location", "Unknown page")
            )

            if key not in seen:
                seen.add(key)
                results.append({
                    "file": key[0],
                    "location": key[1],
                    "snippet": chunk[:250]
                })

    return results

# DOCUMENT VERIFICATION UI

st.divider()
st.header("🔍 Document Verification & Search")

search_term = st.text_input(
    "Enter a name, roll number or keyword"
)

if st.button("Search Documents"):
    if search_term.strip():
        results = find_exact_term(
            search_term,
            all_chunks,
            all_metadata
        )

        if results:
            st.success("✅ Found in the uploaded documents!")

            for result in results:
                st.write("📄 File:", result["file"])
                st.write("📍 Location:", result["location"])
                st.write("📝 Matching content:")
                st.write(result["snippet"])
                st.divider()
        else:
            st.error(
                "❌ Not found in the currently processed documents."
            )
    else:
        st.warning("Please enter a name or keyword.")

#  QUESTION ANSWERING 

def ask_question(question):

    query_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    )

    query_vector = np.asarray(
        query_embedding
    ).astype("float32")

    k = min(5, combined_index.ntotal)

    distances, indices = combined_index.search(
        query_vector, k
    )

    context_parts = []
    sources = []

    for idx in indices[0]:

        if idx < 0:
            continue

        context_parts.append(all_chunks[idx])

        metadata = all_metadata[idx]

        source = (
            f"{metadata['source_file']} - "
            f"{metadata['location']}"
        )

        if source not in sources:
            sources.append(source)

    context = "\n\n".join(context_parts)

    prompt = f"""
You are an intelligent document assistant.

Answer the question using ONLY the provided document context.

If the answer is not available in the context,
clearly say that the information is not available
in the uploaded documents.

Explain answers clearly and accurately.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text, sources


#  CHAT INTERFACE 

if "messages" not in st.session_state:
    st.session_state.messages = []

if "messages" in st.session_state:

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("📄 View Sources"):
                    for source in message["sources"]:
                        st.write("•", source)


st.info(
    f"Knowledge base: {len(base_chunks)} saved chunks"
    f" | Total searchable chunks: {len(all_chunks)}"
)

question = st.chat_input(
    "Ask a question about your documents..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Finding information and generating answer..."):

            try:
                answer, sources = ask_question(question)

                st.markdown(answer)

                with st.expander("📄 View Sources"):
                    for source in sources:
                        st.write("•", source)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                st.error(f"Something went wrong: {e}")

st.sidebar.markdown("---")
st.sidebar.caption("Powered by RAG, FAISS and Gemini 2.5 Flash")
