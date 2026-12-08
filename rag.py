
"""Gradio UI and PDF processing logic for the Self-Reflective Agentic RAG system."""

import gradio as gr
import os

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from main import (
    app,
    CHROMA_DB_PATH,
    replace_db,
    clear_db,
    get_db
)


# ─────────────────────────────────────────────────────────────
# PDF PROCESSING
# ─────────────────────────────────────────────────────────────

def process_pdf(file):
    """Load, chunk, and index a PDF into ChromaDB."""

    if file is None:

        return (
            gr.update(value="⚠️ No file selected. Please upload a PDF first."),
            gr.update(interactive=False),
            gr.update(value=""),
            gr.update(value="*Ask a question to get started.*")
        )

    try:

        # Gradio 4+ returns a string path
        file_path = file if isinstance(file, str) else file.name

        # Load PDF
        loader = PyPDFLoader(file_path)

        docs = loader.load()

        if not docs:
            raise ValueError("The uploaded PDF contains no readable pages.")

        # Split documents into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(docs)

        if not chunks:
            raise ValueError(
                "No extractable text found in the PDF. "
                "The document may be scanned or image-based."
            )

        # Replace the previous collection with the new PDF
        replace_db(chunks)

        print(f"Successfully indexed {len(chunks)} chunks.")

        return (
            gr.update(
                value=(
                    f"✅ Ready — {len(chunks)} chunks indexed "
                    f"from {len(docs)} pages."
                )
            ),
            gr.update(interactive=True),
            gr.update(value=""),
            gr.update(value="*Ask a question to get started.*")
        )

    except Exception as e:

        print(f"PDF processing error: {e}")

        # Check whether an older document is still available
        try:
            get_db()
            old_document_available = True
        except Exception:
            old_document_available = False

        return (
            gr.update(value=f"❌ Processing failed: {str(e)}"),
            gr.update(interactive=old_document_available),
            gr.update(value=""),
            gr.update(value="*Ask a question to get started.*")
        )


# ─────────────────────────────────────────────────────────────
# CLEAR PDF
# ─────────────────────────────────────────────────────────────

def clear_pdf():
    """Clear the current ChromaDB collection and reset the UI."""

    try:

        clear_db()

        print("Document cleared successfully.")

        return (
            None,
            gr.update(
                value="🗑️ Document cleared. Upload a new PDF to continue."
            ),
            gr.update(interactive=False),
            gr.update(value=""),
            gr.update(value="*Ask a question to get started.*"),
            gr.update(value="")
        )

    except Exception as e:

        print(f"Error clearing PDF: {e}")

        return (
            gr.update(),
            gr.update(value=f"❌ Error clearing document: {str(e)}"),
            gr.update(interactive=True),
            gr.update(),
            gr.update(),
            gr.update()
        )


# ─────────────────────────────────────────────────────────────
# QUESTION ANSWERING
# ─────────────────────────────────────────────────────────────

def ask_question(question):
    """Run the RAG graph and return reflection log and final answer."""

    if not question or not question.strip():

        return (
            gr.update(value=""),
            gr.update(value="*Ask a question to get started.*")
        )

    # Verify that a document is available
    try:

        get_db()

    except Exception:

        return (
            gr.update(
                value="⚠️ No document loaded. Upload and process a PDF first."
            ),
            gr.update(value="")
        )

    try:

        result = app.invoke({

            "query": question.strip(),

            "search_query": question.strip(),

            "iteration": 0

        })

        reflection_log = result.get("reflection_log", [])

        iterations = result.get("iteration", 0)

        answer = result.get(
            "answer",
            "No answer was generated."
        )

        # Format reflection log
        separator = "\n" + "─" * 60 + "\n"

        log_text = (
            f"Total retrieval iterations: {iterations}\n"
            + separator
        )

        log_text += (
            separator.join(reflection_log)
            if reflection_log
            else "No reflection data."
        )

        return (
            gr.update(value=log_text),
            gr.update(value=answer)
        )

    except Exception as e:

        print(f"Inference error: {e}")

        return (
            gr.update(value=f"❌ Error during inference: {str(e)}"),
            gr.update(value="")
        )


# ─────────────────────────────────────────────────────────────
# CLEAR QUESTION
# ─────────────────────────────────────────────────────────────

def clear_question():
    """Clear the question input, reflection log, and answer."""

    return (
        "",
        gr.update(value=""),
        gr.update(value="*Ask a question to get started.*")
    )


# ─────────────────────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────────────────────

with gr.Blocks(

    theme=gr.themes.Soft(),

    title="Self-Reflective Agentic RAG",

    css="""
        .header-box {
            text-align: center;
            padding: 8px 0 4px 0;
        }

        .section-label {
            font-weight: 600;
            margin-bottom: 4px;
        }
    """

) as demo:

    # ── Header ──

    gr.Markdown(
        """
        <div class="header-box">

        # 🔄 Self-Reflective Agentic RAG

        **Powered by GROQ · all-MiniLM-L6-v2 · LangGraph**

        </div>

        > This system doesn't answer right after retrieval. It **grades**
        > the retrieved context for relevance and sufficiency,
        > **rewrites the query** if context is lacking, and only generates
        > an answer once the context passes validation —
        > reducing hallucinations through an iterative retrieval loop.
        """,

        elem_classes="header-box"
    )

    gr.Markdown("---")

    # ── Main layout ──

    with gr.Row(equal_height=False):

        # Left column — Document Management

        with gr.Column(scale=1, min_width=280):

            gr.Markdown("### 📄 Document")

            file_input = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
                file_count="single",
                type="filepath"
            )

            with gr.Row():

                proc_btn = gr.Button(
                    "⚙️ Process",
                    variant="primary",
                    scale=2
                )

                clear_pdf_btn = gr.Button(
                    "🗑️ Clear",
                    variant="secondary",
                    scale=1
                )

            status_box = gr.Textbox(
                label="Status",
                value="No document loaded.",
                interactive=False,
                lines=2
            )

        # Right column — Q&A

        with gr.Column(scale=2):

            gr.Markdown("### 💬 Ask a Question")

            q_input = gr.Textbox(
                label="Question",
                placeholder="What does the document say about…?",
                lines=3
            )

            with gr.Row():

                ask_btn = gr.Button(
                    "🔍 Ask",
                    variant="primary",
                    interactive=False,
                    scale=3
                )

                clear_q_btn = gr.Button(
                    "✖ Clear",
                    variant="secondary",
                    scale=1
                )

    gr.Markdown("---")

    # ── Reflection Loop ──

    with gr.Accordion(
        "🔄 Self-Reflection Loop (retrieval grading & query refinement)",
        open=False
    ):

        gr.Markdown(
            "_Each iteration shows the LLM's verdict on the retrieved "
            "context. A `NO` verdict triggers query rewriting and a new "
            "retrieval attempt._"
        )

        reflection_log_box = gr.Textbox(
            label="Grading Log",
            lines=12,
            interactive=False,
            placeholder="Reflection logs will appear here after you ask a question."
        )

    # ── Final Answer ──

    gr.Markdown("### 📝 Answer")

    answer_box = gr.Markdown(
        value="*Ask a question to get started.*"
    )

    # ─────────────────────────────────────────────────────────
    # EVENT WIRING
    # ─────────────────────────────────────────────────────────

    # Process PDF

    proc_btn.click(

        fn=process_pdf,

        inputs=[file_input],

        outputs=[
            status_box,
            ask_btn,
            reflection_log_box,
            answer_box
        ],

        concurrency_limit=1

    )

    # Clear PDF

    clear_pdf_btn.click(

        fn=clear_pdf,

        inputs=[],

        outputs=[
            file_input,
            status_box,
            ask_btn,
            reflection_log_box,
            answer_box,
            q_input
        ],

        concurrency_limit=1

    )

    # Ask question

    ask_btn.click(

        fn=ask_question,

        inputs=[q_input],

        outputs=[
            reflection_log_box,
            answer_box
        ],

        concurrency_limit=1

    )

    # Clear question

    clear_q_btn.click(

        fn=clear_question,

        inputs=[],

        outputs=[
            q_input,
            reflection_log_box,
            answer_box
        ]

    )


# ─────────────────────────────────────────────────────────────
# APPLICATION START
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    demo.queue()

    demo.launch()
