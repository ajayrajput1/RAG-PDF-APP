from dotenv import load_dotenv
load_dotenv()

import os
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load PDF
loader = PyPDFLoader("./GRU.pdf")
docs = loader.load()

# Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
docs = text_splitter.split_documents(docs)

# Embeddings
embedding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

# Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("pdf-index")

vector_store = PineconeVectorStore(index=index, embedding=embedding)

# Store documents
vector_store.add_documents(docs)