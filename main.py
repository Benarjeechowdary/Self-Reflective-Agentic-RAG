
"""Backend for the Self-Reflective Agentic RAG system."""

import os
import threading
from typing import TypedDict, List, Annotated

from operator import add
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from langgraph.graph import StateGraph, START, END

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────

load_dotenv("./config.env")

model = ChatGroq(
    model="openai/gpt-oss-120B",
    temperature=0
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Use an absolute path to avoid different working directories
CHROMA_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "chroma_db"
)

COLLECTION_NAME = "self_reflective_rag"

# Shared vector store reference
vectorstore = None

# Prevent simultaneous retrieval and deletion
DB_LOCK = threading.RLock()


# ─────────────────────────────────────────────────────────────
# CHROMADB MANAGEMENT
# ─────────────────────────────────────────────────────────────

def get_db() -> Chroma:
    """Return the existing ChromaDB vector store."""

    global vectorstore

    with DB_LOCK:

        if vectorstore is not None:
            return vectorstore

        if not os.path.exists(CHROMA_DB_PATH):
            raise RuntimeError("No document has been uploaded.")

        db = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings
        )

        if db._collection.count() == 0:
            raise RuntimeError("No documents are indexed.")

        vectorstore = db

        return vectorstore


def replace_db(chunks):
    """Replace the existing collection with a new PDF's chunks."""

    global vectorstore

    with DB_LOCK:

        # Delete the previous collection
        clear_db()

        # Create a new collection with the new PDF
        db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DB_PATH
        )

        vectorstore = db

        print("New ChromaDB collection created successfully.")

        return db


def clear_db():
    """Delete the current collection without deleting the database directory."""

    global vectorstore

    with DB_LOCK:

        db = vectorstore

        # Handle an existing database after application restart
        if db is None and os.path.exists(CHROMA_DB_PATH):

            db = Chroma(
                collection_name=COLLECTION_NAME,
                persist_directory=CHROMA_DB_PATH,
                embedding_function=embeddings
            )

        if db is not None:
            db.delete_collection()

        vectorstore = None

        print("ChromaDB collection cleared successfully.")


# ─────────────────────────────────────────────────────────────
# LANGGRAPH STATE
# ─────────────────────────────────────────────────────────────

class ReflectiveRag(TypedDict, total=False):

    file: str
    query: str
    context: str

    score: Annotated[List[float], add]

    feedback: str
    iteration: int

    answer: str
    answerable: bool

    search_query: str


# ─────────────────────────────────────────────────────────────
# RETRIEVAL NODE
# ─────────────────────────────────────────────────────────────

def retrieve_data(state: ReflectiveRag):

    query = state.get("search_query", "")

    if not query:
        return {"context": ""}

    print("Retrieving data from vectorstore....")

    # Keep the lock while retrieving documents
    with DB_LOCK:

        vectorstore = get_db()

        docs = vectorstore.similarity_search(
            query,
            k=3
        )

    context = "\n\n".join(
        [
            f"[Chunk {i + 1}]:\n{doc.page_content}"
            for i, doc in enumerate(docs)
        ]
    )

    print(f"Retrieved {len(docs)} documents.")

    return {"context": context}


# ─────────────────────────────────────────────────────────────
# RETRIEVAL QUALITY CHECK
# ─────────────────────────────────────────────────────────────

class Retrievecheck(BaseModel):

    score: float = Field(
        description="Relevance score of retrieved documents to the query",
        ge=0,
        le=1
    )

    feedback: str = Field(
        description="Feedback on retrieved documents",
        min_length=1,
        max_length=500
    )

    answerable: bool = Field(default=False)


st_model = model.with_structured_output(
    Retrievecheck,
    method="json_schema"
)


def retrieve_quality_check(state: ReflectiveRag):

    print("Analysing retrieval quality...")

    query = state["query"]
    docs = state.get("context", "")

    # Handle empty retrieval without calling the LLM
    if not docs.strip():

        return {
            "score": [0.0],
            "feedback": "No relevant documents were retrieved.",
            "answerable": False
        }

    prompt = PromptTemplate.from_template("""
You are an expert evaluator for a Retrieval Augmented Generation system.

Evaluate whether the retrieved context contains sufficient
information to answer the user's original question.

Original question:
{query}

Retrieved context:
{context}

Scoring guidelines:

1. Score 1.0: Context directly and sufficiently answers the question.
2. Score 0.8: Context answers most important parts of the question.
3. Score 0.5: Context contains partially useful information.
4. Score 0.2: Context is only loosely related to the question.
5. Score 0.0: Context is completely unrelated.

Important rules:
- Evaluate the retrieved context, not just the rewritten query.
- Do not assume information exists if it is not present.
- Do not penalize context for not containing every minor detail.
- Preserve the original question's intent.
- Do not give a high score merely because the context
  contains related terminology.

Return a relevance score and a brief explanation.
Also determine whether the context is sufficient to answer
the original question.
""")

    chain = prompt | st_model

    result = chain.invoke({
        "query": query,
        "context": docs
    })

    print(f"Retrieval score: {result.score}")
    print(f"Feedback: {result.feedback}")

    return {
        "score": [result.score],
        "feedback": result.feedback,
        "answerable": result.answerable
    }


# ─────────────────────────────────────────────────────────────
# CONDITIONAL ROUTING
# ─────────────────────────────────────────────────────────────

def create_route(state: ReflectiveRag):

    iteration = state.get("iteration", 0)

    scores = state.get("score", [])

    score = scores[-1] if scores else 0.0

    if score >= 0.9 or state.get("answerable", False):
        return "generate"

    if iteration >= 3:
        return "out_of_context"

    return "modify"


# ─────────────────────────────────────────────────────────────
# OUT OF CONTEXT NODE
# ─────────────────────────────────────────────────────────────

def out_of_context(state: ReflectiveRag):

    return {
        "answer": (
            "Sorry, the uploaded document does not contain "
            "sufficient information to answer your question. "
            "Please ask a question related to the document's content."
        )
    }


# ─────────────────────────────────────────────────────────────
# QUERY REWRITING NODE
# ─────────────────────────────────────────────────────────────

def modify_query(state: ReflectiveRag):

    print("Modifying query...")

    query = state["query"]
    docs = state.get("context", "")

    parser = StrOutputParser()

    iteration = state.get("iteration", 0) + 1

    prompt = PromptTemplate.from_template("""
You are a query rewriting assistant for a RAG system.

Your task is to rewrite the user's original query to improve
document retrieval.

Rules:

1. Preserve the original intent and meaning of the user's query.
2. Never change the subject or introduce unrelated topics.
3. Do not generate questions based on retrieved documents.
4. Improve searchability using relevant keywords and
   alternative terminology.
5. If the original query is unrelated to the documents,
   preserve its original meaning rather than forcing it
   to match the documents.

Original query:
{query}

Retrieved context:
{context}

Feedback:
{feedback}

Generate only an improved search query.
""")

    chain = prompt | model | parser

    new_query = chain.invoke({
        "query": query,
        "context": docs,
        "feedback": state.get("feedback", "")
    })

    print(f"New search query: {new_query}")

    return {
        "search_query": new_query.strip(),
        "iteration": iteration
    }


# ─────────────────────────────────────────────────────────────
# ANSWER GENERATION NODE
# ─────────────────────────────────────────────────────────────

def generate(state: ReflectiveRag):

    print("Generating response...")

    query = state["query"]

    context = state.get("context", "")

    parser = StrOutputParser()

    prompt = PromptTemplate.from_template("""
You are a helpful assistant that generates responses
based strictly on the provided document context.

Rules:
- Answer using only the provided context.
- Do not introduce external information.
- If the context does not contain the answer, clearly say
  that you do not have enough context.
- Provide a clear and accurate response.

Question:
{query}

Context:
{context}

Answer:
""")

    chain = prompt | model | parser

    results = chain.invoke({
        "query": query,
        "context": context
    })

    return {"answer": results}


# ─────────────────────────────────────────────────────────────
# LANGGRAPH WORKFLOW
# ─────────────────────────────────────────────────────────────

workflow = StateGraph(ReflectiveRag)

workflow.add_node("retrieve_data", retrieve_data)

workflow.add_node(
    "retrieve_relevance_check",
    retrieve_quality_check
)

workflow.add_node("modify", modify_query)

workflow.add_node("generate", generate)

workflow.add_node("out_of_context", out_of_context)


workflow.add_edge(START, "retrieve_data")

workflow.add_edge(
    "retrieve_data",
    "retrieve_relevance_check"
)

workflow.add_conditional_edges(
    "retrieve_relevance_check",
    create_route,
    {
        "generate": "generate",
        "modify": "modify",
        "out_of_context": "out_of_context"
    }
)

workflow.add_edge("modify", "retrieve_data")

workflow.add_edge("generate", END)

workflow.add_edge("out_of_context", END)


app = workflow.compile()

print("Self-Reflective Agentic RAG backend initialized.")
