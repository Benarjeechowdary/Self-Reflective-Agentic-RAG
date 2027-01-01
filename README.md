# Self-Reflective Agentic RAG

A document question-answering app that checks whether retrieved PDF passages are relevant before generating an answer. When the first retrieval is insufficient, the LangGraph workflow can refine the search query and try again instead of immediately answering from weak context.

## Features

- Upload and index a PDF through a Gradio web interface.
- Split document text into overlapping chunks and store embeddings in ChromaDB.
- Retrieve the three most similar chunks for each question.
- Use an LLM to assess whether retrieved context is sufficient; refine the query and retry when needed.
- Generate answers grounded in the uploaded document, or report when the document does not provide enough information.
- Keep the vector database on disk between app runs. Uploading another PDF replaces the active collection; use **Clear** in the app to remove it.

## Application demo

Record the app running locally and save the video in the repository as `demo/app-demo.mp4`. Once that file is pushed to the `main` branch, it will render in the player below.

<video src="https://raw.githubusercontent.com/Benarjeechowdary/Self-Reflective-Agentic-RAG/main/demo/app-demo.mp4" controls width="100%">
  Your browser does not support embedded video. <a href="https://raw.githubusercontent.com/Benarjeechowdary/Self-Reflective-Agentic-RAG/main/demo/app-demo.mp4">Download the demo video</a>.
</video>

## How it works

1. **Process a PDF:** The app extracts text from the PDF, splits it into 1,000-character chunks with 200 characters of overlap, and indexes those chunks.
2. **Retrieve context:** For a question (and, if needed, a rewritten search query), ChromaDB finds the three closest chunks.
3. **Reflect and route:** The LLM grades the retrieved context. Sufficient context proceeds to answer generation; otherwise, the workflow rewrites the search query and retries, up to three refinements.
4. **Answer or abstain:** The answer is generated from the retrieved context. If the context remains insufficient, the app returns a message that the document cannot answer the question.

## Requirements

- Python 3.10 or newer
- A Groq API key
- Internet access on first run to download the embedding model (`sentence-transformers/all-MiniLM-L6-v2`)

## Run locally

Run these commands from the repository root.

### 1. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Configure the Groq API key

Create a `config.env` file in the repository root:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

The app loads this file when starting. Keep your real API key private; `config.env` is excluded from version control.

### 4. Start the app

```bash
python rag.py
```

Open the local URL printed by Gradio in the terminal (commonly `http://127.0.0.1:7860`). Upload a PDF, select **Process**, and then enter a question.

## Project structure

```text
.
├── main.py          # LangGraph workflow, Groq model, embeddings, and ChromaDB setup
├── rag.py           # Gradio interface and PDF ingestion
├── main.ipynb       # Notebook for exploring the RAG workflow
├── requirements.txt # Python dependencies
├── config.env       # Local API-key configuration (create this; do not commit it)
├── demo/
│   └── app-demo.mp4  # Local app walkthrough video
└── chroma_db/       # Local persistent vector database (created/updated by the app)
```

## Notes

- The configured chat model is `openai/gpt-oss-120B` through Groq.
- The active ChromaDB collection is local to this project. Treat indexed documents and the database as local application data.
- Scanned or image-only PDFs may not contain extractable text and cannot be indexed without OCR.
- `main.ipynb` is an exploratory notebook; run the Gradio app with `python rag.py`.
