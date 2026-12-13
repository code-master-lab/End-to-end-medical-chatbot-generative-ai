# End-to-end-medical-chatbot-generative-ai


## How to run?
### STEPS:

Clone the repository
```bash
Project repo: https://github.com/
```
### STEP 01- Create a conda environment after opening the repository

```bash
conda create -n medibot python=3.10 -y
conda activate medibot
```




### STEP 02- install the requirements

```bash

pip install -r requirements.txt

```

```
pip install -e . Very crucial step Add our identity into the environment
Identity means the folder which gives the name to the project
```

### STEP 03- Create a `.env` file

Add these required keys before starting the app:

```bash
PINECONE_API_KEY=your_pinecone_api_key
GROQ_API_KEY=your_groq_api_key
PINECONE_INDEX_NAME=medicalbot-integrated
PAGEINDEX_API_KEY=your_pageindex_api_key
```

### STEP 04- Run the FastAPI app

```bash
uvicorn app:app --host 0.0.0.0 --port 8080 --reload
```

Open the app at `http://localhost:8080/`.
FastAPI docs are available at `http://localhost:8080/docs`.



                  ┌───────────────────────────────┐
                  │   1. INPUT DOCUMENT           │
                  │  (PDF / Text / Website)       │
                  └───────────────────────────────┘
                                 │
                                 ▼
                 ┌────────────────────────────────┐
                 │   2. CHUNKING                  │
                 │ Document is broken into        │
                 │ small text pieces (“chunks”)   │
                 └────────────────────────────────┘
                                 │
                    Each chunk is processed
                                 │
                                 ▼
        ┌──────────────────────────────────────────────────┐
        │             3. EMBEDDINGS                        │
        │ Chunk → Vector (list of numbers that represent   │
        │ the *meaning* of the chunk)                      │
        └──────────────────────────────────────────────────┘
                                 │
                                 ▼
     ┌──────────────────────────────────────────────────────┐
     │         4. SEMANTIC SEARCH INDEX                     │
     │ Vector DB builds index for fast “meaning search”     │
     │ (HNSW / IVF / ANN algorithms)                        │
     └──────────────────────────────────────────────────────┘
                                 │
                                 ▼
       ┌─────────────────────────────────────────────────┐
       │          5. KNOWLEDGE BASE                      │
       │ All chunks + embeddings + metadata + index      │
       │ = Your AI-searchable knowledge                  │
       └─────────────────────────────────────────────────┘
                                 │
                                 ▼
             ┌────────────────────────────────────┐
             │   6. USER QUESTION                 │
             │  (User asks a query)               │
             └────────────────────────────────────┘
                                 │
                                 ▼
      ┌───────────────────────────────────────────────────────┐
      │ 7. QUESTION EMBEDDING                                 │
      │ Question → Vector (meaning of the question)           │
      └───────────────────────────────────────────────────────┘
                                 │
                                 ▼
     ┌─────────────────────────────────────────────────────────┐
     │     8. SEMANTIC SEARCH (Vector Similarity Search)       │
     │ Database finds chunks whose meaning is closest          │
     │ to the question vector                                  │
     └─────────────────────────────────────────────────────────┘
                                 │
                                 ▼
         ┌────────────────────────────────────────────┐
         │     9. TOP RELEVANT CHUNKS SELECTED       │
         │ These chunks contain the answer context    │
         └────────────────────────────────────────────┘
                                 │
                                 ▼
     ┌───────────────────────────────────────────────────────────┐
     │           10. LLM ANSWERING (RAG)                          │
     │ LLM reads:                                                 │
     │   • User Question                                          │
     │   • Retrieved Relevant Chunks                              │
     │ Then generates a final, accurate answer using context.     │
     └───────────────────────────────────────────────────────────┘

     
```



project/
│
├── app.py # FastAPI backend (production-ready)
├── requirements.txt # dependencies for hosting
├── render.yaml # Render deployment configuration
├── .env # API keys (not pushed to GitHub)
│
├── src/
│ ├── helper.py # embeddings, Pinecone and PageIndex retrieval helpers
│ ├── prompt.py # system prompt for LLM
│ └── init.py
│
├── Data2/
│ ├── medical_doc_id.json
│ └── medical_tree.json
│
├── frontend_part/
│ ├── chat.html # frontend UI
│ └── style.css # UI styling
│
└── research/
└── trials.ipynb # testing notebook (not used in hosting)
```

### Chat modes

MediBot supports three retrieval modes: **fast** uses Pinecone similarity search, **precise** uses PageIndex document retrieval, and **hybrid** combines both. `src/helper.py` contains the retrieval logic for Pinecone and PageIndex. The repository uses the capitalized `Data2/` folder name, which must stay consistent for Linux/Render deployments.

<hr>

<div style="
  margin-top: 30px;
  padding: 22px;
  background-color: #111827;
  border-left: 4px solid #2563eb;
  border-radius: 8px;
  color: #e5e7eb;
">

  <h3 style="
    margin-top: 0;
    color: #93c5fd;
  ">
    📘 Read Full Project Documentation
  </h3>

  <p style="
    font-size: 14px;
    line-height: 1.6;
  ">
    For a deep engineering-level explanation of architecture, failures,
    fixes, and final RAG system design, read the complete documentation below.
  </p>

  <a href="https://code-master-lab.github.io/documentation-file-end-to-end-medical-chatbot/"
     target="_blank"
     style="
       display: inline-block;
       margin-top: 12px;
       padding: 10px 18px;
       background-color: #2563eb;
       color: #ffffff;
       text-decoration: none;
       border-radius: 6px;
       font-weight: 600;
     ">
     Open Documentation
  </a>

</div>







