from langchain_ollama.llms import OllamaLLM
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import PGVector
from bs4 import SoupStrainer
import re
import os

# --- CONFIG ---
# LLM Provider Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:1b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Embedding Provider Configuration
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama")
EMBED_MODEL = os.getenv("EMBED_MODEL", "mxbai-embed-large")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

# Database Configuration
CONNECTION_STRING = os.getenv("DB_CONN")

# --- INITIALIZE ---
# Initialize LLM based on provider
if LLM_PROVIDER.lower() == "openai":
    llm = ChatOpenAI(model=OPENAI_MODEL, api_key=OPENAI_API_KEY)
else:
    llm = OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA_HOST)

# Initialize embeddings based on provider
if EMBED_PROVIDER.lower() == "openai":
    embeddings = OpenAIEmbeddings(model=OPENAI_EMBED_MODEL, api_key=OPENAI_API_KEY)
else:
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST)

# --- PROMPT TEMPLATE ---
default_template = """
You are an expert on answering questions based on excerpts you are given.

Here are the excerpts: {excerpts}

Here is the question you must answer: {question}"
"""
prompt_template = ChatPromptTemplate.from_template(default_template)


# --- FUNCTIONS ---
def clean_document_content(doc):
    text = re.sub(r'[\n\r]+', ' ', doc.page_content)
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    text = text.replace('\xa0', ' ') 

    doc.page_content = text
    return doc

def clean_model_response(output):
    text = re.sub(r'[\n\r]+', ' ', output)
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    text = text.replace('\xa0', ' ')

    return text

def load_and_embed_pdf(pdf_path: str, collection_name: str):
    """Loads a PDF, splits it, embeds, and stores chunks in Postgres."""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=500, length_function=len, add_start_index=True
    )

    chunks = text_splitter.split_documents(pages)
    db_config = dict(
        connection_string=CONNECTION_STRING,
        collection_name=collection_name,
        distance_strategy="cosine",
    )

    db = PGVector.from_documents(
        embedding=embeddings, documents=chunks, **db_config
    )

    return {"status": "success", "chunks": len(chunks), "collection": collection_name}

def load_and_embed_webpage(url: str, collection_name: str):
    """Loads a webpage, splits it, embeds, and stores chunks in Postgres."""
    loader = WebBaseLoader(
        web_path=url,
        bs_kwargs=dict(
            parse_only=SoupStrainer(
                ["p", "li", "article", "main", "span", "h1", "h2", "h3", "div"]
            ),
        ),
    )

    pages = loader.load()

    cleaned_pages = [clean_document_content(page) for page in pages]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""], 
    )

    chunks = text_splitter.split_documents(cleaned_pages)

    db_config = dict(
        connection_string=CONNECTION_STRING,
        collection_name=collection_name,
        distance_strategy="cosine",
    )

    db = PGVector.from_documents(
        embedding=embeddings,
        documents=chunks,
        **db_config
    )

    return {"status": "success", "chunks": len(chunks), "collection": collection_name}

def call_model(question: str, collection_name: str):
    """Queries the vector DB and calls the model."""
    db = PGVector(
        connection_string=CONNECTION_STRING,
        collection_name=collection_name,
        embedding_function=embeddings,
    )

    results = db.similarity_search_with_relevance_scores(question, k=3)
    excerpts = "\n\n---\n\n".join([doc.page_content for doc, score in results])
    prompt = prompt_template.format(excerpts=excerpts, question=question)
    response = llm.invoke(prompt)
    # Optional
    response = clean_model_response(response)

    return {"question": question, "response": response}


def update_prompt(new_template: str):
    """Allows changing the system prompt at runtime."""
    global prompt_template
    prompt_template = ChatPromptTemplate.from_template(new_template)
    return {"status": "prompt updated"}

def get_relevant_chunks(question: str, collection_name: str, k: int = 3):
    """Returns the top-k chunks from the DB without invoking the model."""
    db = PGVector(
        connection_string=CONNECTION_STRING,
        collection_name=collection_name,
        embedding_function=embeddings,
    )

    results = db.similarity_search_with_relevance_scores(question, k=k)
    chunks = [{"content": doc.page_content, "score": score} for doc, score in results]

    return {"question": question, "chunks": chunks}

def get_all_chunks(collection_name: str):
    """Return all chunks in a given collection."""
    db = PGVector(
        connection_string=CONNECTION_STRING,
        collection_name=collection_name,
        embedding_function=embeddings,
    )

    # Fetch all documents (no similarity search)
    all_docs = db.similarity_search_with_relevance_scores("", k=10000)  # big k to get all
    chunks = [{"content": doc.page_content, "score": score} for doc, score in all_docs]
    return {"collection": collection_name, "chunks": chunks}

def get_nth_chunk(collection_name: str, n: int):
    """Return the nth chunk in the collection."""
    db = PGVector(
        connection_string=CONNECTION_STRING,
        collection_name=collection_name,
        embedding_function=embeddings,
    )

    all_docs = db.similarity_search_with_relevance_scores("", k=10000)
    if n < 0 or n >= len(all_docs):
        return {"error": f"Invalid chunk index {n}. Total chunks: {len(all_docs)}"}
    
    doc, score = all_docs[n]
    return {"collection": collection_name, "index": n, "content": doc.page_content, "score": score}

def preview_prompt(question: str, collection_name: str, k: int = 3):
    """Generates the final prompt string without invoking the model."""
    db = PGVector(
        connection_string=CONNECTION_STRING,
        collection_name=collection_name,
        embedding_function=embeddings,
    )

    results = db.similarity_search_with_relevance_scores(question, k=k)
    excerpts = "\n\n---\n\n".join([doc.page_content for doc, score in results])
    prompt = prompt_template.format(excerpts=excerpts, question=question)

    return {"question": question, "prompt": prompt}

def delete_collection(collection_name: str):
    """Permanently deletes a PGVector collection (table) from the database."""
    db = PGVector(
        connection_string=CONNECTION_STRING,
        collection_name=collection_name,
        embedding_function=embeddings,
    )

    db.delete_collection()

    return {"status": "collection deleted", "collection": collection_name}