from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
import os
from dotenv import load_dotenv
load_dotenv()

# load documents
def read_documents(pdf_path):
    loader = PyPDFDirectoryLoader(pdf_path)
    doc = loader.load()
    return doc

# split documents/ chunk
def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    split_docs = splitter.split_documents(documents)
    return split_docs

# embed
def store_embeddings(documents):
    embeddings = OpenAIEmbeddings()
    PineconeVectorStore.from_documents(documents, embeddings, index_name=os.getenv("PINECONE_INDEX_NAME"), text_key="text")
    print("Embeddings stored successfully")

# delete records
def delete_records():
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX_NAME"))
    index.delete(delete_all=True)
    print("Records deleted successfully")
