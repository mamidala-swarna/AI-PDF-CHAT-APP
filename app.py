
import os
import hashlib
import tempfile
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="AI PDF Chat App",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF Chat Application")
st.caption("Upload your PDF and ask questions using AI.")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Check your .env file.")
    st.stop()


# ==========================================
# 2. LOAD EMBEDDING MODEL (CACHED)
# ==========================================

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ==========================================
# 3. LOAD GROQ MODEL (CACHED)
# ==========================================

@st.cache_resource
def load_llm():

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=GROQ_API_KEY
    )


# ==========================================
# 4. PDF PROCESSING (CACHED)
# ==========================================

@st.cache_resource
def process_pdf(pdf_bytes):

    # Create temporary PDF file
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:

        temp_file.write(pdf_bytes)
        temp_path = temp_file.name

    try:

        # Load PDF
        loader = PyPDFLoader(temp_path)
        pages = loader.load()

        # Split text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(pages)

        if not chunks:
            raise ValueError("No readable text found in this PDF.")

        # Create FAISS vector database
        vector_store = FAISS.from_documents(
            chunks,
            load_embeddings()
        )

        return vector_store, len(chunks)

    finally:

        if os.path.exists(temp_path):
            os.remove(temp_path)


# ==========================================
# 5. INITIALIZE SESSION STATE
# ==========================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_pdf_hash" not in st.session_state:
    st.session_state.current_pdf_hash = None


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.header("📄 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    process_button = st.button(
        "🚀 Process PDF",
        use_container_width=True
    )

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by Groq, HuggingFace and FAISS.")


# ==========================================
# 7. PROCESS UPLOADED PDF
# ==========================================

if process_button:

    if uploaded_file is None:

        st.warning("Please upload a PDF first.")

    else:

        pdf_bytes = uploaded_file.getvalue()

        pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()

        if pdf_hash == st.session_state.current_pdf_hash:

            st.info("This PDF is already processed.")

        else:

            with st.spinner("Processing PDF... Please wait."):

                try:

                    vector_store, total_chunks = process_pdf(pdf_bytes)

                    st.session_state.vector_store = vector_store

                    st.session_state.current_pdf_hash = pdf_hash

                    st.session_state.messages = []

                    st.success(
                        f"PDF processed successfully! "
                        f"{total_chunks} chunks created."
                    )

                except Exception as e:

                    st.error(f"PDF processing failed: {str(e)}")


# ==========================================
# 8. CHAT INTERFACE
# ==========================================

if st.session_state.vector_store is not None:

    st.divider()

    st.subheader("💬 Chat with your PDF")

    # Display chat history
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Get user question
    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:

        # Display user message
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Searching PDF and generating answer..."):

                try:

                    # Retrieve relevant chunks
                    results = st.session_state.vector_store.similarity_search(
                        question,
                        k=3
                    )

                    # Prepare context
                    context = "\n\n".join(
                        doc.page_content for doc in results
                    )

                    # Prepare source pages
                    source_pages = sorted(set(
                        doc.metadata.get("page", 0) + 1
                        for doc in results
                    ))

                    # Prompt
                    prompt = f"""
                    You are an intelligent PDF assistant.

                    Answer the question using only the information
                    available in the PDF context below.

                    If the answer is not available in the context,
                    clearly say that the information is not found
                    in the uploaded PDF.

                    PDF CONTEXT:
                    {context}

                    QUESTION:
                    {question}

                    Give a clear, accurate and easy-to-understand answer.
                    """

                    # Call Groq
                    response = load_llm().invoke(prompt)

                    answer = response.content

                    # Add source references
                    answer += "\n\n**Source pages:** " + ", ".join(
                        map(str, source_pages)
                    )

                    st.markdown(answer)

                    # Save assistant response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    st.error(f"Error generating answer: {str(e)}")

else:

    st.info(
        "👈 Upload a PDF and click 'Process PDF' "
        "to start chatting."
    )

    st.markdown(
        """
        ### How to use this application

        1. Upload your PDF document.
        2. Click **Process PDF**.
        3. Wait for FAISS to create the vector database.
        4. Ask questions in the chat box.
        5. Get answers generated by Groq AI.
        """
    )
