# RAG Pipeline with LangChain

A Retrieval-Augmented Generation (RAG) pipeline that allows you to embed documents (PDFs and web pages) into a vector database and query them using LLMs. Supports both local inference with Ollama and cloud-based OpenAI models. Built with Flask, LangChain, PostgreSQL with pgvector extension.

## What This Project Does

This RAG pipeline enables you to:
- Load and embed PDF documents and web pages into a vector database
- Perform semantic search on your embedded documents
- Ask questions about your documents and get AI-generated answers based on relevant context
- Customize the AI prompt template
- Inspect and manage your document chunks and collections

## Prerequisites

Before you begin, you must have the following installed on your system:

### 1. Docker Desktop
Download and install [Docker Desktop](https://www.docker.com/products/docker-desktop)

Make sure Docker Desktop is running before proceeding.

### 2. LLM Provider (Choose One or Both)

#### Option A: Ollama (Local, Free)
Download and install [Ollama](https://ollama.ai)

After installing Ollama, download the required models:

```bash
# Download the LLM model (default: gemma3:1b)
ollama pull gemma3:1b

# Download the embedding model
ollama pull mxbai-embed-large
```

Make sure Ollama is running before starting the application.

#### Option B: OpenAI (Cloud-based, Requires API Key)
Sign up for an OpenAI API key [here](https://platform.openai.com/api-keys)

You'll need to add your API key to the `.env` file (see Configuration section below).

### 3. Python 3.11+ (Optional)
Only needed if you want to run the application outside of Docker.

You can download it [here](https://www.python.org/downloads/)

## Installation

1. Clone or download this repository

2. Navigate to the project directory:
```bash
cd /path/to/RAG-pipeline-with-langchain
```

3. Set up your environment configuration:

   **Create a `.env` file** by copying `.env.example`:

   **On macOS/Linux:**
   ```bash
   cp .env.example .env
   ```

   **On Windows (Command Prompt):**
   ```cmd
   copy .env.example .env
   ```

   **Or manually:** Just duplicate the `.env.example` file and rename it to `.env`

4. Edit the `.env` file with your configuration:
   - **For Ollama (local, free):** Keep `LLM_PROVIDER=ollama` and `EMBED_PROVIDER=ollama`
   - **For OpenAI (cloud):** Set `LLM_PROVIDER=openai`, `EMBED_PROVIDER=openai`, and add your `OPENAI_API_KEY`
   - **Database:** Update `DB_CONN` with your database credentials (replace `name:password` with actual values)

5. Make sure Docker Desktop is running and your chosen LLM provider is ready:
   - **If using Ollama:** Ensure Ollama is running (`ollama serve`)
   - **If using OpenAI:** Verify your API key is set in `.env`

6. Start the application using Docker Compose:
```bash
docker-compose up --build
```

This will:
- Start a PostgreSQL database with pgvector extension (port 5432)
- Build and start the Flask API server (port 5050)

## Configuration

The application is configured using environment variables defined in your `.env` file. Here are all available options:

### LLM Provider Settings

- `LLM_PROVIDER`: Choose your LLM provider (`ollama` or `openai`, default: `ollama`)
- `EMBED_PROVIDER`: Choose your embedding provider (`ollama` or `openai`, default: `ollama`)

### Ollama Configuration (when LLM_PROVIDER=ollama or EMBED_PROVIDER=ollama)

- `OLLAMA_MODEL`: The Ollama LLM model to use (default: `gemma3:1b`)
- `OLLAMA_HOST`: URL to your Ollama instance (default: `http://host.docker.internal:11434`)
- `EMBED_MODEL`: The Ollama embedding model to use (default: `mxbai-embed-large`)

### OpenAI Configuration (when LLM_PROVIDER=openai or EMBED_PROVIDER=openai)

- `OPENAI_API_KEY`: Your OpenAI API key (required for OpenAI usage)
- `OPENAI_MODEL`: The OpenAI model to use (default: `gpt-4o-mini`)
- `OPENAI_EMBED_MODEL`: The OpenAI embedding model (default: `text-embedding-3-small`)

### Database Configuration

- `DB_CONN`: PostgreSQL connection string (format: `postgresql+psycopg2://user:password@host:port/database`)
- `POSTGRES_USER`: PostgreSQL user name
- `POSTGRES_PASSWORD`: PostgreSQL password

### Configuration Examples

**Example 1: Ollama Only (Local, Free)**
```env
LLM_PROVIDER=ollama
EMBED_PROVIDER=ollama
OLLAMA_MODEL=gemma3:1b
OLLAMA_HOST=http://host.docker.internal:11434
EMBED_MODEL=mxbai-embed-large
POSTGRES_USER=myuser
POSTGRES_PASSWORD=mypassword
DB_CONN=postgresql+psycopg2://myuser:mypassword@db:5432/langchain_rag
```

**Example 2: OpenAI Only (Cloud)**
```env
LLM_PROVIDER=openai
EMBED_PROVIDER=openai
OPENAI_API_KEY=sk-proj-your-key-here
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBED_MODEL=text-embedding-3-small
POSTGRES_USER=myuser
POSTGRES_PASSWORD=mypassword
DB_CONN=postgresql+psycopg2://myuser:mypassword@db:5432/langchain_rag
```

**Example 3: Mixed (Ollama LLM + OpenAI Embeddings)**
```env
LLM_PROVIDER=ollama
EMBED_PROVIDER=openai
OLLAMA_MODEL=gemma3:1b
OLLAMA_HOST=http://host.docker.internal:11434
OPENAI_API_KEY=sk-proj-your-key-here
OPENAI_EMBED_MODEL=text-embedding-3-small
POSTGRES_USER=myuser
POSTGRES_PASSWORD=mypassword
DB_CONN=postgresql+psycopg2://myuser:mypassword@db:5432/langchain_rag
```

## API Endpoints

The API runs on `http://localhost:5050`. All endpoints accept JSON payloads and return JSON responses.

### 1. Embed a PDF Document

Load a PDF file, split it into chunks, embed them, and store in the vector database.

**Endpoint:** `POST /embed_pdf`

**Request Body:**
```json
{
  "pdf_path": "path/to/your/document.pdf",
  "collection_name": "my_collection"
}
```

**Example:**
```bash
curl -X POST http://localhost:5050/embed_pdf \
  -H "Content-Type: application/json" \
  -d '{
    "pdf_path": "name.pdf",
    "collection_name": "langchain_vectors_rag"
  }'
```

**Response:**
```json
{
  "status": "success",
  "chunks": 42,
  "collection": "langchain_vectors_rag"
}
```

### 2. Embed a Web Page

Load a webpage, extract its content, split into chunks, embed them, and store in the vector database.

**Endpoint:** `POST /embed_webpage`

**Request Body:**
```json
{
  "url": "https://example.com/article",
  "collection_name": "my_collection"
}
```

**Example:**
```bash
curl -X POST http://localhost:5050/embed_webpage \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://en.wikipedia.org/wiki/Machine_learning",
    "collection_name": "ml_docs"
  }'
```

**Response:**
```json
{
  "status": "success",
  "chunks": 38,
  "collection": "ml_docs"
}
```

### 3. Ask a Question (Call Model)

Query the vector database with a question, retrieve relevant chunks, and generate an AI response.

**Endpoint:** `POST /call_model`

**Request Body:**
```json
{
  "question": "Your question here",
  "collection_name": "my_collection"
}
```

**Example:**
```bash
curl -X POST http://localhost:5050/call_model \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is machine learning?",
    "collection_name": "ml_docs"
  }'
```

**Response:**
```json
{
  "question": "What is machine learning?",
  "response": "Machine learning is a subset of artificial intelligence..."
}
```

### 4. Get Relevant Chunks

Retrieve the top-k most relevant document chunks for a question without generating an AI response.

**Endpoint:** `POST /get_chunks`

**Request Body:**
```json
{
  "question": "Your question here",
  "collection_name": "my_collection",
  "k": 3
}
```

**Example:**
```bash
curl -X POST http://localhost:5050/get_chunks \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is my name?",
    "collection_name": "langchain_vectors_rag",
    "k": 5
  }'
```

**Response:**
```json
{
  "question": "What is my name?",
  "chunks": [
    {
      "content": "Document chunk text here...",
      "score": 0.85
    }
  ]
}
```

### 5. Preview Prompt

See the exact prompt that will be sent to the LLM, including the retrieved context chunks.

**Endpoint:** `POST /preview_prompt`

**Request Body:**
```json
{
  "question": "Your question here",
  "collection_name": "my_collection",
  "k": 3
}
```

**Example:**
```bash
curl -X POST http://localhost:5050/preview_prompt \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is my name?",
    "collection_name": "langchain_vectors_rag"
  }'
```

**Response:**
```json
{
  "question": "What is my name?",
  "prompt": "You are an expert on answering questions based on excerpts you are given.\n\nHere are the excerpts: [chunks here]\n\nHere is the question you must answer: What is my name?"
}
```

### 6. Update Prompt Template

Change the system prompt template used for generating responses.

**Endpoint:** `POST /update_prompt`

**Request Body:**
```json
{
  "template": "Your custom prompt template with {excerpts} and {question} placeholders"
}
```

**Example:**
```bash
curl -X POST http://localhost:5050/update_prompt \
  -H "Content-Type: application/json" \
  -d '{
    "template": "You are a helpful assistant. Context: {excerpts}\n\nQuestion: {question}"
  }'
```

**Response:**
```json
{
  "status": "prompt updated"
}
```

### 7. Get All Chunks

Retrieve all chunks stored in a specific collection.

**Endpoint:** `POST /all_chunks`

**Request Body:**
```json
{
  "collection_name": "my_collection"
}
```

**Example:**
```bash
curl -X POST http://localhost:5050/all_chunks \
  -H "Content-Type: application/json" \
  -d '{
    "collection_name": "langchain_vectors_rag"
  }'
```

**Response:**
```json
{
  "collection": "langchain_vectors_rag",
  "chunks": [
    {
      "content": "First chunk content...",
      "score": 0.0
    },
    {
      "content": "Second chunk content...",
      "score": 0.0
    }
  ]
}
```

### 8. Get Nth Chunk

Retrieve a specific chunk by its index in the collection.

**Endpoint:** `POST /nth_chunk`

**Request Body:**
```json
{
  "collection_name": "my_collection",
  "n": 0
}
```

**Example:**
```bash
curl -X POST http://localhost:5050/nth_chunk \
  -H "Content-Type: application/json" \
  -d '{
    "collection_name": "langchain_vectors_rag",
    "n": 5
  }'
```

**Response:**
```json
{
  "collection": "langchain_vectors_rag",
  "index": 5,
  "content": "This is the content of the 6th chunk...",
  "score": 0.0
}
```

### 9. Delete Collection

Permanently delete a collection and all its chunks from the database.

**Endpoint:** `POST /delete_collection`

**Request Body:**
```json
{
  "collection_name": "my_collection"
}
```

**Example:**
```bash
curl -X POST http://localhost:5050/delete_collection \
  -H "Content-Type: application/json" \
  -d '{
    "collection_name": "old_collection"
  }'
```

**Response:**
```json
{
  "status": "collection deleted",
  "collection": "old_collection"
}
```

## Usage Workflow

Here's a typical workflow for using the RAG pipeline:

1. Start the services:
```bash
docker-compose up --build
```

2. Embed your documents:
```bash
# Embed a PDF
curl -X POST http://localhost:5050/embed_pdf \
  -H "Content-Type: application/json" \
  -d '{"pdf_path": "mydoc.pdf", "collection_name": "my_docs"}'

# Or embed a webpage
curl -X POST http://localhost:5050/embed_webpage \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com", "collection_name": "my_docs"}'
```

3. Ask questions about your documents:
```bash
curl -X POST http://localhost:5050/call_model \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main topics?", "collection_name": "my_docs"}'
```

4. Stop the services when done:
```bash
docker-compose down
```

## Troubleshooting

### Ollama Connection Issues
If you get connection errors to Ollama:
- Make sure Ollama is running: `ollama serve`
- Verify models are downloaded: `ollama list`
- Check that `host.docker.internal` resolves correctly in your Docker environment

### Database Connection Issues
- Ensure PostgreSQL container is running: `docker ps`
- Check container logs: `docker logs rag_postgres`

### Port Already in Use
If port 5050 or 5432 is already in use:
- Change the port mapping in `docker-compose.yml`
- Or stop the service using that port

## Project Structure

```
.
├── app.py                 # Flask API server with endpoints
├── rag_pipeline.py        # Core RAG logic (embedding, retrieval, generation)
├── docker-compose.yml     # Docker services configuration
├── Dockerfile            # Container image for the Flask app
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Technologies Used

- **Flask**: Web framework for the REST API
- **LangChain**: Framework for building LLM applications
- **Ollama**: Local LLM inference engine (optional)
- **OpenAI**: Cloud-based LLM and embeddings provider (optional)
- **PostgreSQL + pgvector**: Vector database for storing embeddings
- **Docker**: Containerization and orchestration
- **PyPDF**: PDF document loading
- **BeautifulSoup4**: Web page parsing

## License

This project is provided as-is for educational purposes.