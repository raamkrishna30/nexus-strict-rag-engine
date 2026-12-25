# Nexus Strict RAG Engine

Local, zero-hallucination document QA system built with Streamlit, ChromaDB, and Ollama, with multi-tier live web search fallback.

## Features
- Strict Document QA from uploaded PDF and image files (with OCR support) using ChromaDB and Ollama embeddings
- Casual chat routing for greetings and small talk without triggering retrieval or web search
- Multi-tier web fallback: Tavily API -> Wikipedia REST API -> Bing search fallback
- Secret hygiene using environment variables (`os.getenv`)

## Tech Stack
- Streamlit
- ChromaDB (`PersistentClient`)
- Ollama (`qwen2.5`, `nomic-embed-text`)
- Tavily API (`tavily-python`), `requests`, `BeautifulSoup`
- `langchain-text-splitters`, `pypdf`, `easyocr`

## Setup
1. Create and activate a virtual environment, then install dependencies.
2. Start Ollama and pull `qwen2.5` and `nomic-embed-text`:
   ```bash
   ollama pull qwen2.5
   ollama pull nomic-embed-text 
   ```
3. Copy .env.example to .env or set TAVILY_API_KEY in your shell:
    ```PowerShell
        $env:TAVILY_API_KEY="tvly-..."
        ```

## Run the App
    ```PowerShell
    streamlit run app.py
    ```