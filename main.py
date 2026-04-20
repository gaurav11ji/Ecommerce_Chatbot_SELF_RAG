from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, TypedDict, Literal

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END

# =============================
#  LOAD ENV
# =============================
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# =============================
#  FASTAPI INIT
# =============================
app = FastAPI()

# CORS (frontend connect ke liye)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================
#  REQUEST MODEL
# =============================
class ChatRequest(BaseModel):
    question: str

# =============================
#  LOAD DOCUMENTS
# =============================
docs = (
    PyPDFLoader("data/01_Privacy_Policy.pdf").load()
    + PyPDFLoader("data/02_Terms_and_Conditions.pdf").load()
    + PyPDFLoader("data/03_Return_and_Refund_Policy.pdf").load()
    + PyPDFLoader("data/04_Shipping_Policy.pdf").load()
    + PyPDFLoader("data/05_Contact_Us.pdf").load()
)

# =============================
#  CHUNKING
# =============================
chunks = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=150
).split_documents(docs)

# =============================
#  VECTOR STORE
# =============================
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vector_store = FAISS.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

# =============================
#  LLM
# =============================
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# =============================
#  STATE
# =============================
class State(TypedDict):
    question: str
    retrieval_query: str
    rewrite_tries: int
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str
    issup: str
    retries: int

# =============================
# 1 DECIDE RETRIEVAL
# =============================
class RetrieveDecision(BaseModel):
    should_retrieve: bool

prompt_decide = ChatPromptTemplate.from_messages([
    ("system", "Decide if retrieval is needed. Return JSON with should_retrieve"),
    ("human", "{question}")
])

llm_decide = llm.with_structured_output(RetrieveDecision)

def decide_retrieval(state: State):
    res = llm_decide.invoke(
        prompt_decide.format_messages(question=state["question"])
    )
    return {"need_retrieval": res.should_retrieve}

# =============================
# 2 RETRIEVE
# =============================
def retrieve(state: State):
    q = state.get("retrieval_query") or state["question"]
    return {"docs": retriever.invoke(q)}

# =============================
# 3 RELEVANCE FILTER
# =============================
class RelDecision(BaseModel):
    is_relevant: bool

rel_prompt = ChatPromptTemplate.from_messages([
    ("system", "Check if document is relevant to question"),
    ("human", "Question: {question}\nDocument: {doc}")
])

llm_rel = llm.with_structured_output(RelDecision)

def filter_docs(state: State):
    rel_docs = []
    for d in state.get("docs", []):
        res = llm_rel.invoke(
            rel_prompt.format_messages(
                question=state["question"],
                doc=d.page_content
            )
        )
        if res.is_relevant:
            rel_docs.append(d)

    return {"relevant_docs": rel_docs}


# =============================
# DIRECT GENERATION (NEW)
# =============================
direct_generation_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using general knowledge. If unsure say 'I don't know'."),
    ("human", "{question}")
])

def generate_direct(state: State):
    out = llm.invoke(
        direct_generation_prompt.format_messages(
            question=state["question"]
        )
    )
    return {"answer": out.content}


# =============================
# NO ANSWER FOUND (NEW)
# =============================
def no_answer_found(state: State):
    return {
        "answer": "Sorry, I couldn't find relevant information in GlowAura documents."
    }


# =============================
# 4 GENERATE
# =============================
prompt_gen = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY using given context. Do not hallucinate."),
    ("human", "Question: {question}\nContext: {context}")
])

def generate(state: State):
    context = "\n\n".join([d.page_content for d in state.get("relevant_docs", [])])

    if not context:
        return {"answer": "No answer found.", "context": ""}

    out = llm.invoke(
        prompt_gen.format_messages(
            question=state["question"],
            context=context
        )
    )

    return {"answer": out.content, "context": context}

# =============================
# 5 ISSUP CHECK
# =============================
class SupDecision(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"]

sup_prompt = ChatPromptTemplate.from_messages([
    ("system", "Check if answer is fully supported by context"),
    ("human", "Q:{question}\nA:{answer}\nC:{context}")
])

llm_sup = llm.with_structured_output(SupDecision)

def is_sup(state: State):
    res = llm_sup.invoke(
        sup_prompt.format_messages(
            question=state["question"],
            answer=state["answer"],
            context=state["context"]
        )
    )
    return {"issup": res.issup}

# =============================
# 6 REVISE LOOP
# =============================
rev_prompt = ChatPromptTemplate.from_messages([
    ("system", "Revise answer strictly using context"),
    ("human", "Q:{question}\nA:{answer}\nC:{context}")
])

def revise(state: State):
    out = llm.invoke(
        rev_prompt.format_messages(
            question=state["question"],
            answer=state["answer"],
            context=state["context"]
        )
    )

    return {
        "answer": out.content,
        "retries": state.get("retries", 0) + 1
    }

# =============================
#  ROUTING
# =============================
def route_retrieval(s):
    return "retrieve" if s["need_retrieval"] else "generate_direct"

def route_relevance(s):
    return "generate" if s.get("relevant_docs") else "no_answer_found"

def route_sup(s):
    if s.get("issup") == "fully_supported":
        return "END"
    if s.get("retries", 0) >= 2:
        return "END"
    return "revise"

# =============================
#  GRAPH
# =============================
g = StateGraph(State)

# --------------------
# NODES
# --------------------
g.add_node("decide", decide_retrieval)
g.add_node("retrieve", retrieve)
g.add_node("filter", filter_docs)
g.add_node("generate", generate)
g.add_node("issup", is_sup)
g.add_node("revise", revise)

# NEW NODES (IMPORTANT)
g.add_node("generate_direct", generate_direct)
g.add_node("no_answer_found", no_answer_found)

# --------------------
# EDGES
# --------------------
g.add_edge(START, "decide")

# decide → (retrieve OR direct)
g.add_conditional_edges("decide", route_retrieval, {
    "retrieve": "retrieve",
    "generate_direct": "generate_direct"
})

# direct → END
g.add_edge("generate_direct", END)

# retrieve → filter
g.add_edge("retrieve", "filter")

# filter → (generate OR no_answer_found)
g.add_conditional_edges("filter", route_relevance, {
    "generate": "generate",
    "no_answer_found": "no_answer_found"
})

# no_answer_found → END
g.add_edge("no_answer_found", END)

# generate → issup
g.add_edge("generate", "issup")

# issup → (END OR revise)
g.add_conditional_edges("issup", route_sup, {
    "END": END,
    "revise": "revise"
})

# revise loop
g.add_edge("revise", "issup")

# --------------------
# COMPILE
# --------------------
app_graph = g.compile()

# =============================
#  API
# =============================
@app.post("/chat")
def chat(req: ChatRequest):
    try:
        state = {
            "question": req.question,
            "retrieval_query": req.question,
            "rewrite_tries": 0,
            "docs": [],
            "relevant_docs": [],
            "context": "",
            "answer": "",
            "issup": "",
            "retries": 0
        }

        result = app_graph.invoke(state)

        return {
            "answer": result.get("answer", "No answer found")
        }

    except Exception as e:
        return {"answer": "Server error: " + str(e)}

