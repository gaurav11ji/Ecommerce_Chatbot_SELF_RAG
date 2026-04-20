# GlowAura AI Chatbot (Self-RAG Based)

This project is an AI-powered chatbot built for a cosmetic brand (GlowAura).  
It is designed to answer user queries strictly based on company documents such as privacy policy, return policy, shipping policy, etc.

The system uses a Self-RAG (Self-Reflective Retrieval-Augmented Generation) approach, where the model not only retrieves information but also verifies and improves its own answers before returning them.

---

## Project Overview

The chatbot works as a document-aware assistant. Instead of generating generic answers, it tries to:

- Decide whether retrieval is required
- Fetch relevant documents
- Filter irrelevant information
- Generate grounded answers
- Validate and refine responses

This makes the system more reliable and reduces hallucination.

---

## Tech Stack

- FastAPI (Backend API)
- LangChain (RAG pipeline)
- LangGraph (workflow orchestration)
- FAISS (vector database)
- OpenAI (LLM + embeddings)
- HTML/CSS/JS (Frontend)

---

## Folder Structure

```
project/
│
├── main.py
├── index.html
├── requirements.txt
├── .env
│
├── data/
│   ├── Privacy Policy
│   ├── Terms & Conditions
│   ├── Return & Refund
│   ├── Shipping Policy
│   └── Contact
```

---

## How the System Works (Self-RAG Flow)

The system follows a structured pipeline:

### Step 1: Decide Retrieval

The system first checks whether the question actually requires document retrieval.

- If not required → it directly answers using the LLM
- If required → it proceeds to document retrieval

---

### Step 2: Retrieve Documents

Relevant documents are retrieved from the FAISS vector store based on the query.

---

### Step 3: Relevance Filtering

Each retrieved document is checked:

- Relevant documents are kept
- Irrelevant ones are removed

If no relevant documents are found:
- The system returns a "no answer found" response and ends the flow

---

### Step 4: Answer Generation

If relevant documents exist:

- The system generates an answer strictly using the document context
- It avoids adding external or fabricated information

---

### Step 5: Hallucination Check (is_sup)

The generated answer is validated against the context.

Three possible outcomes:

- fully_supported  
- partially_supported  
- no_support  

If the answer is not fully supported:
- It is revised and checked again
- This loop can run multiple times (limited retries)

---

### Step 6: Answer Usefulness Check

Even if the answer is correct, the system checks:

- Does it actually answer the user's question?

If not:
- The system can go back and re-process the query

---

## Self-RAG Graph Flow

```
START
  ↓
Decide Retrieval
  ├── No → Generate Direct → END
  └── Yes
        ↓
     Retrieve
        ↓
     Filter Docs
        ├── No Relevant → No Answer → END
        └── Relevant Found
              ↓
           Generate
              ↓
            is_sup
              ├── Fully Supported → END
              └── Not Supported → Revise → is_sup (loop)
```

---

## Key Features

- Context-aware responses
- Hallucination reduction using validation loop
- Multi-step reasoning with LangGraph
- Document-based answering (policy grounded)
- Clean frontend with chat UI
- API-based backend (FastAPI)

---

## Running Locally

### 1. Install dependencies
```
pip install -r requirements.txt
```

### 2. Add environment variable
```
OPENAI_API_KEY=your_key
```

### 3. Run backend
```
uvicorn main:app --reload
```

### 4. Open frontend
Open `index.html` in browser

---

## API Endpoint

POST `/chat`

Request:
```
{
  "question": "What is the refund policy?"
}
```

Response:
```
{
  "answer": "..."
}
```

---

## Deployment

- Backend: Render
- Frontend: Netlify

---

## Notes

This project focuses on building a reliable RAG system rather than a generic chatbot.  
The goal is to ensure that every answer is grounded in the provided documents and passes internal validation checks before being returned.

---

## Future Improvements

- Query rewriting loop (full self-RAG enhancement)
- Chat history and memory
- Streaming responses
- Better UI interactions
- Analytics and feedback system
