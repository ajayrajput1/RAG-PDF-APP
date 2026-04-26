import streamlit as st
import os
from dotenv import load_dotenv
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import HumanMessage

# Load env
load_dotenv()

# --- CONFIG ---
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "pdf-index"

# --- INIT ---
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

embedding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

vector_store = PineconeVectorStore(
    index=index,
    embedding=embedding
)

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# --- STREAMLIT UI ---
st.set_page_config(page_title="📚 PDF Chat App", layout="wide")

st.title("📚 Chat with Your Books")
st.write("Upload PDFs and ask questions from them.")

# --- FILE UPLOAD ---
uploaded_files = st.file_uploader(
    "Upload your PDF books",
    type="pdf",
    accept_multiple_files=True
)

# --- PROCESS FILES ---
if uploaded_files:
    if st.button("📥 Process & Store PDFs"):
        with st.spinner("Processing documents..."):
            all_docs = []

            for uploaded_file in uploaded_files:
                # Save temp file
                with open(uploaded_file.name, "wb") as f:
                    f.write(uploaded_file.read())

                loader = PyPDFLoader(uploaded_file.name)
                docs = loader.load()

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                docs = splitter.split_documents(docs)
                all_docs.extend(docs)

            vector_store.add_documents(all_docs)

        st.success("✅ PDFs processed and stored in Pinecone!")

# --- TOOL ---
@tool
def getcontext(query: str):
    """Fetch relevant context from vector database"""
    results = vector_store.similarity_search(query=query, k=3)
    return str(results)

# --- AGENT ---
agent = create_agent(
    model=model,
    tools=[getcontext]
)

# --- CHAT SECTION ---
st.subheader("💬 Ask Questions")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_query = st.text_input("Ask something about your PDFs...")

if st.button("Ask"):
    if user_query:
        with st.spinner("Thinking..."):
            response = agent.invoke({
                "messages": [HumanMessage(user_query)]
            })

            answer = response["messages"][-1].text

            st.session_state.chat_history.append(
                ("You", user_query)
            )
            st.session_state.chat_history.append(
                ("Bot", answer)
            )

# --- DISPLAY CHAT ---
for role, msg in st.session_state.chat_history:
    if role == "You":
        st.markdown(f"**🧑 {role}:** {msg}")
    else:
        st.markdown(f"**🤖 {role}:** {msg}")


#pip install streamlit langchain pinecone-client langchain-google-genai langchain-pinecone langchain-community python-dotenv pypdf
 