from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
import os
from dotenv import load_dotenv
load_dotenv()

# query
def query_documents(query, k=3):
    embeddings = OpenAIEmbeddings()
    vectorstore = PineconeVectorStore(index_name=os.getenv("PINECONE_INDEX_NAME"), embedding=embeddings)
    results = vectorstore.similarity_search(query, k=k)
    return results

def get_retriever(k=3):
    embeddings = OpenAIEmbeddings()
    vectorstore = PineconeVectorStore(index_name=os.getenv("PINECONE_INDEX_NAME"), embedding=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": k})
