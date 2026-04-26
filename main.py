from dotenv import load_dotenv
load_dotenv()

import os

from langchain_mistralai import ChatMistralAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings 
from langchain_pinecone import PineconeVectorStore
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from pinecone import Pinecone


embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("pdf-index")

vector_store = PineconeVectorStore(embedding=embeddings,index=index)

@tool
def getcontext(query:str):
    """Use this tool to get more information for fulfilling the user demand
    
    Provide the query parameter for what are you looking for"""

    result = vector_store.similarity_search(query=query,k=2)

    return str(result)

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

agent = create_agent(model=model,tools=[getcontext])

response = agent.invoke({  
    "messages" : [HumanMessage("Explain Bidirectional LSTM")]
})

print(response["messages"][-1].text)

#Done Brother Now let's create ui for this using streamlit



