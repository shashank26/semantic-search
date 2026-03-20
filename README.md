# Semantic Search Prototype

This project is a small retrieval-augmented question answering prototype over local text files.

It currently:
- Reads `.txt` files from `./python-docs`
- Splits the text into overlapping token-based chunks
- Creates dense embeddings with `BAAI/bge-small-en-v1.5`
- Builds a FAISS dense index
- Builds a BM25 sparse index
- Retrieves results with both dense and sparse search
- Merges the retrieved chunks
- Sends the retrieved context to a local `llama3` model through Ollama
- Re-ranks retrieved chunks with `BAAI/bge-reranker-base`
- Generates an answer again using the re-ranked context

## Project Files

- `semantic_chunker.py`: main script that loads data, chunks documents, builds indexes, searches, reranks, and asks the LLM for an answer
- `read.py`: loads text from `./python-docs`
- `prompt_llama3.py`: sends prompts to a local Ollama server at `http://localhost:11434`
- `embedding_batcher.py`: batches chunks before embedding
- `embedding_providers/bge_embedding_provider.py`: local embedding model provider
- `embedding_providers/open_ai_embedding_provider.py`: optional OpenAI embedding provider, not used by default
- `chunk.py`: chunk data structure
- `lib.py`: vector normalization helper

## Prerequisites

You need:
- Python 3.10+
- `pip`
- A local Ollama installation
- The Ollama `llama3` model downloaded locally
- Internet access during first run for Hugging Face model downloads unless they are already cached

The code expects a `python-docs/` folder containing `.txt` files.

## Python Dependencies

Install the required packages in a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install numpy requests faiss-cpu tiktoken rank-bm25 sentence-transformers python-dotenv openai
```

Notes:
- `sentence-transformers` will also pull in PyTorch and Hugging Face dependencies.
- `openai` and `python-dotenv` are only needed for the optional OpenAI embedding provider.

## Ollama Setup

Start Ollama and make sure `llama3` is available:

```bash
ollama serve
```

In another terminal:

```bash
ollama pull llama3
```

## How To Run

Run the main pipeline with:

```bash
python semantic_chunker.py
```

The script will:
1. Load text content from `python-docs`
2. Chunk the text
3. Generate embeddings
4. Build a FAISS index and BM25 index
5. Search both indexes for a hardcoded query
6. Ask `llama3` to answer using the retrieved context
7. Re-rank the retrieved chunks and generate a second answer

## Current Behavior

A few things are currently hardcoded in the code:
- The query is fixed in `semantic_chunker.py` as `"What are documentation bugs?"`
- The document folder is fixed as `./python-docs`
- The LLM endpoint is fixed as local Ollama at `http://localhost:11434/api/generate`
- The default embedding provider is `BGEEmbeddingProvider`

## Optional OpenAI Embeddings

There is an alternative provider in `embedding_providers/open_ai_embedding_provider.py`.
If you switch the code to use it, set these environment variables:

```bash
export OPENAI_API_KEY=your_api_key
export MODEL=text-embedding-3-small
```

## Important Limitation

`read.py` currently reads only `.txt` files matched directly under `python-docs/` using `folder.glob("*.txt")`.
It does not walk nested subdirectories in its current form.

## Example Workflow

```bash
source venv/bin/activate
ollama serve
python semantic_chunker.py
```

## Expected Output

When the script runs successfully, it should print:
- The number of indexed chunks
- One answer from the initial merged retrieval results
- One answer from the re-ranked results
