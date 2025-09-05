import os
import shutil
import tempfile
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import json
import uvicorn
import uuid
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import PyPDF2
from io import BytesIO
from .documentProcessor import DocumentProcessor
from .agent import Config, FinancialAnalystAgent
import requests
from fin_agent_fastapi.backend.src.logger import setup_logger

logger = setup_logger(__name__)

app = FastAPI(title="Financial Analyst Agent API")

# mount the audio directory as a static files directory
app.mount("/audio", StaticFiles(directory="audio_output"), name="audio")

current_dir = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(current_dir, 'config', 'config.json')

with open(config_path, 'r') as config_file:
    config_data = json.load(config_file)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config = Config(
    openai_api_key=config_data.get("OPENAI_API_KEY"),
    openai_model_name=config_data.get("OPENAI_MODEL_NAME"),
    google_api_key=config_data.get("GOOGLE_API_KEY"),
    google_model_name=config_data.get("GOOGLE_MODEL_NAME"),
    alpha_vantage_api_key=config_data.get("ALPHA_VANTAGE_API_KEY"),
    model_type=config_data.get("DEFAULT_MODEL_TYPE", "openai"),
    chunk_size = int(config_data.get("CHUNK_SIZE", 1000)),
    chunk_overlap = int(config_data.get("CHUNK_OVERLAP", 200)),
    top_k_documents = int(config_data.get("TOP_K_DOCUMENTS", 5))   
)

# agent = FinancialAnalystAgent(config)
agent = None

class SetModelRequest(BaseModel):
    model_type: str
    model_name: Optional[str] = None
    local_model_path: Optional[str] = None

@app.post("/set_model")
async def set_model(request: SetModelRequest):
    global agent
    global config
    try:
        config.model_type = request.model_type
        agent = FinancialAnalystAgent(config)

        return {"status": "success", "message": f"Model set to {request.model_type}."}
    except Exception as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})

@app.post("/ingest/file")
async def ingest_pdf_file(file: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        processor = DocumentProcessor(config)
        with open(tmp_path, "rb") as f:
            pdf_bytes = f.read()

        pdf_reader = PyPDF2.PdfReader(BytesIO(pdf_bytes))
        text = ""
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n--- Page {page_num + 1} ---\n{page_text}"
        documents = processor.chunk_document(text)
        agent.rag_system.setup_vectorstore(documents)
        os.remove(tmp_path)
        return {"status": "success", "message": "PDF file ingested."}
    except Exception as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})

@app.post("/ingest/url")
async def ingest_pdf_url(pdf_url: str = File(...)):
    try:
        response = requests.get(pdf_url)
        response.raise_for_status()
        pdf_bytes = response.content

        processor = DocumentProcessor(config)
        pdf_reader = PyPDF2.PdfReader(BytesIO(pdf_bytes))
        text = ""
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n--- Page {page_num + 1} ---\n{page_text}"
        documents = processor.chunk_document(text)
        agent.rag_system.setup_vectorstore(documents)
        return {"status": "success", "message": "PDF from URL ingested."}
    except Exception as e:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(e)})

class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = "default"

@app.post("/query")
async def query_agent(request: QueryRequest):
    try:
        logger.info(f"Received query: {request.query}")
        response = agent.process_query(request.query, session_id=request.session_id)
        logger.info(f"Received query: {request.query}")        
        return {"response": response}
    except Exception as e:
        logger.exception("Error during query processing")        
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/voice_query")
async def voice_query(audio: UploadFile = File(...)):
    try:
        audio_content = await audio.read()
        # if audio.filename:
        #     file_extension = os.path.splitext(audio.filename)[1] or ".wav"
        
        # with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
        #     tmp_file.write(audio_content)
        #     tmp_file_path = tmp_file.name        

        response = agent.process_voice_query(audio_content)
        # Handle different response formats
        if isinstance(response, dict):
            if "audio_bytes" in response:
                # Save audio to a file instead of returning bytes
                audio_bytes = response["audio_bytes"]
                
                # Create audio output directory if it doesn't exist
                audio_dir = "audio_output"
                os.makedirs(audio_dir, exist_ok=True)
                
                # Generate unique filename
                audio_filename = f"response_{uuid.uuid4().hex}.wav"
                audio_path = os.path.join(audio_dir, audio_filename)
                
                # Save audio to file
                with open(audio_path, "wb") as f:
                    f.write(audio_bytes)
                
                return {
                    "response": response.get("response", ""),
                    "audio_url": f"/audio/{audio_filename}"  # Return URL to audio file
                }
            else:
                return response
        else:
            return {"response": str(response)}
            
    except Exception as e:
        print(f"Error in voice_query: {str(e)}") 
        return {"error": f"Voice query failed: {str(e)}"}

@app.get("/audio/{filename}")
async def get_audio(filename: str):
    file_path = os.path.join("audio_output", filename)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="audio/wav")
    else:
        return {"error": "Audio file not found"}
    

@app.get("/")
def root():
    return {"message": "Financial Analyst Agent API is running."}

if __name__ == '__main__':
    try:
        port = int(config_data.get("FASTAPI_PORT", 8000))
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=port,
            log_level="debug",
            log_config=None,
            workers=1
        )
    except Exception as e:
        logger.error(f"Failed to start uvicorn: {e}")
        raise