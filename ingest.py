import os
import argparse
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def compute_embeddings(directory_path):
    # 1. Load data
    print(f"Loading stories from {directory_path}...")
    
    # FIX: Added loader_kwargs={'encoding': 'utf-8'} to handle special characters
    loader = DirectoryLoader(
        directory_path, 
        glob="**/*.txt", 
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'}
    )
    
    docs = loader.load()
    
    # 2. Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # 3. Initialize Embeddings (Mistral) and Vector DB (Chroma)
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    print(f"Successfully processed {len(splits)} chunks into the vector database.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLI Command 1: compute-embeddings")
    parser.add_argument("path", help="Path to the folder containing story files")
    args = parser.parse_args()
    
    compute_embeddings(args.path)