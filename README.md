# Semantic Resume Search & Agent System
## Overview
This project implements two related tasks:
### Task 1 - Resume Analysis System
- resume preprocessing and chunking
- embedding generation and vector indexing
- semantic search
- structured candidate summaries with supporting evidence
### Task 2 - ReAct Agent
- agent built on top of the indexed data
- tool-based architecture (search, details, general knowledge)
- dynamic tool selection based on user queries
---
## Assignment Details
The system processes a dataset of resumes, builds a vector index, and allows:
- semantic search for candidates
- structured summarization of candidate profiles
- retrieval of supporting resume chunks
On top of this, an agent is implemented using LlamaIndex ReAct pattern with tools:
- `search_candidates`
- `candidate_details`
- `general_knowledge`

The agent decides which tool to use based on the user query.

---

## Project Structure
app.py                 # Streamlit UI for resume search  
agent_app.py           # Streamlit UI for agent  
main.py                # index build entry point  
chunking.py            # chunk creation logic  
data_prepare.py        # dataset loading and preprocessing  
db_helper.py           # vector DB and retrieval  
summary.py             # candidate summarization  
services.py            # business logic layer  
tools.py               # agent tools  
openai_helper.py       # LLM request helper  

---

## How to Build from Scratch

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare environment

Create .env file:

OPENAI_API_KEY=your_key

OPENAI_BASE_URL=your_url

### 3. Build vector index

```bash
python main.py
```

This will:
- load dataset
- clean and split resumes
- build chunks
- create embeddings
- store them in Chroma DB

You can also use smoke test functions for console testing purposes.

---

## How to Run

### Resume Search UI

```bash 
streamlit run app.py
```

Features:
- search candidates by query
- view structured summaries
- inspect supporting resume chunks

---

### Agent UI

```bash
streamlit run agent_app.py
```

## How to Use

### Example queries

- General knowledge:

> What is HRIS?

- Candidate search:

> Find HR candidates with recruitment experience

- Candidate details:

> Show details for candidate 33176873
 
## Deployment

This project is designed as a local application.

To deploy:
	1.	Prepare environment variables
	2.	Build index (main.py)
	3.	Run Streamlit app (app.py or agent_app.py)
 
## Implementation Notes

- Vector storage: ChromaDB
- Embeddings: OpenAI-compatible API
- LLM calls implemented via custom HTTP wrapper (due to environment constraints)
- Candidate details are retrieved using semantic search + metadata filtering
- Agent uses ReAct pattern with tool selection

---

### Limitations

- No persistent caching of LLM summaries (which would allow to avoid unnecessary API calls)
- Agent may proactively call multiple tools in a single interaction
- Context handling is based on memory, not full conversational state graph
- System is optimized for demonstration, not production scale
 
**Note**: This implementation prioritizes clarity and correctness over premature optimization.
 
### LLM Integration

Due to limitations of the provided environment, the standard LlamaIndex OpenAI integration could not be used directly (model availability / parameter compatibility issues).

To address this:
- A custom HTTP wrapper was implemented for direct API calls
- A lightweight custom LLM adapter (`CorporateMiniLLM`) was introduced for agent compatibility

This ensured stable interaction with the available API while keeping the system compatible with LlamaIndex workflows.
 