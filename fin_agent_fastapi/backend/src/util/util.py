from huggingface_hub import snapshot_download
import whisper

snapshot_download(repo_id="BAAI/bge-small-en-v1.5", local_dir="./fin_agent_fastapi/backend/model/bge-small-en-v1.5") #sentence-transformers/all-MiniLM-L6-v2
whisper.load_model("base")