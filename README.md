# F-1 OPT Rules Assistant

A document-grounded question-answering assistant for F-1 Optional Practical Training rules.

The assistant retrieves evidence from official OPT documents, generates answers with Ollama, and provides inline citations to the retrieved excerpts.

## Features

- Processes official OPT source documents
- Uses BM25 retrieval with lexical reranking
- Supports optional dense retrieval
- Generates answers locally with Ollama
- Provides inline citations
- Includes a legal-information disclaimer
- Evaluates answers against verified golden questions
- Provides a Streamlit web interface
- Includes regression tests for retrieval and citation behavior

## Requirements

- macOS, Linux, or Windows
- Python 3.10+
- Ollama
- A local Ollama model such as `llama3`

## Setup

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
