
import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq

load_dotenv()

# 1. Initialize HuggingFace embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Load PDF
loader = PyPDFLoader("energy-saver-guide.pdf")
pages = loader.load()

# 3. Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(pages)

print("Total chunks:", len(chunks))

# 4. Create FAISS vector database
vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

print("Vector database created successfully!")

# 5. Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# 6. Ask questions
while True:

    question = input("\nAsk a question (type exit to quit): ")

    if question.lower() == "exit":
        break

    # Retrieve relevant PDF chunks
    results = vector_store.similarity_search(
        question,
        k=3
    )

    # Prepare context
    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    # Generate answer using Groq
    prompt = f"""
    Answer the question using only the following PDF context.

    If the answer is not available in the context,
    say that the information is not available in the PDF.

    PDF Context:
    {context}

    Question:
    {question}
    """

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)

    print("\nSources:")
    for doc in results:
        print("Page:", doc.metadata.get("page", 0) + 1)
