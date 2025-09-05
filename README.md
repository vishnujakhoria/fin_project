# Financial Analyst Agent

A Proof-of-Concept (PoC) AI agent designed to assist financial analysts by orchestrating a **Retrieval-Augmented Generation (RAG)** pipeline. It facilitates intelligent querying over financial documents and integrates **real-time stock data retrieval**.

---

## Features

- Ingest and analyze financial documents (PDF/URL)
- Answer natural language queries using RAG
- Retrieve live stock data
- Accept both text and voice-based queries
- FastAPI backend with Gradio-based UI
- Dockerized deployment for ease of setup

---

## Project Structure

```
FIN_AGENT
├── .vscode/
├── audio_output/                            # this folder being used to save the audio files being sent to frontend
├── chroma_db/                               # storage for ChromaDB
├── fin_agent_fastapi/
│   ├── backend/
│   │   ├── logs/
│   │   ├── model/                           # embedding models are stored here
│   │   └── src/
│   │       ├── config/
│   │       │   └── config.json              # configuration file to maintain all configurations
│   │       └── util/
│   │           ├── agent.py                 # Main logic for the Financial Analyst Agent
│   │           ├── api.py                   # FastAPI application setup and endpoints
│   │           ├── documentProcessor.py     
│   │           ├── gemini.py
│   │           ├── logger.py
│   │           ├── ollama.py
│   │           ├── queryAnalyser.py
│   │           ├── rag.py
│   │           ├── stockPrice.py
│   │           └── util.py               # util to download embedding models & the whisper model. Works locally
│   └── ui/
│       ├── interface.py
│       └── ui.html
├── architecture.png       # complete architecture diagram for the PoC
├── design_decisions.md    # explaination regarding design decisions
├── docker-compose.yml.    # builds the docker images & containers
├── Dockerfile.fastapi     # dockerfile for backend/agent
├── Dockerfile.gradio      # dockerfile for frontend
├── README.md              # Project documentation
├── requirements.txt       # Project dependencies
└── sample_queries.md      # sample queries to Agent and their answers
```

---

## Installation

### Step 1: Build and Start Containers

Open a terminal and navigate to the root folder of the project. Then execute:

```bash
sudo docker-compose up --build -d
```

This command builds the images and starts the FastAPI and Gradio containers in detached mode.

### Step 2: Install ffmpeg (for Whisper voice input)

Whisper relies on `ffmpeg` for audio processing. If not already installed:

```bash
sudo apt update
sudo apt install ffmpeg
```

> Note: This is required even if you are uploading audio files.

---

## Using the Application

### 1. Access the Gradio UI

In your browser, navigate to:

```
http://<host-ip>:7860
```

Replace `<host-ip>` with your machine's IP address.

### 2. Access FastAPI Docs

Interactive API documentation is available at:

```
http://127.0.0.1:8000/docs
```

---

## API Endpoints

### POST `/ingest`

Ingest a PDF document via file upload or URL.

**Request Body:**
- `file`: *(optional)* Upload a PDF file.
- `url`: *(optional)* Provide a PDF URL.

---

### POST `/query`

Query the ingested documents using natural language.

**Request Body:**
- `query`: The user's question.

---

### POST `/voice_query`

Send a voice-based query to the agent.

**Request Body:**
- `query`: The user's spoken query (converted to text before processing).

---

## Notes

- The default stock API key has a usage limit (25 requests/day). If it fails, update the key in:
- To use OpenAI/Gemini update openAI/Gemini key in config/config.json

  ```
  fin_agent_fastapi/backend/src/config/config.json
  ```

-- IMP: The voice feature will not work if the application is deployed on another machine and being accessed from different machine as Gradio doesn't support it without https access.

-- you can directly run the app by installing requirements from requirement file..
-- pip install -r requirements.txt

now launch the api.py

- python ./fin_agent_fastapi/backend/src/api.py

and UI (separate terminal)
- python ./fin_agent_fastapi/ui/interface.py


--- 

Logs

-- You can view all the logs here: fin_agent_fastapi/backend/logs/agent.log