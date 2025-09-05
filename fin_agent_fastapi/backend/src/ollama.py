import requests
from fin_agent_fastapi.backend.src.logger import setup_logger

logger = setup_logger(__name__)

class OllamaLLM:
    #Simple wrapper for Ollama Llama 3.2 API
    def __init__(self, model_name="llama3.2", base_url="http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url

    def invoke(self, messages):
        #Handle both message objects and formatted messages
        if hasattr(messages, 'format_messages'):
            formatted_messages = messages.format_messages()
            prompt = "\n".join([f"{m.type.capitalize()}: {m.content}" for m in formatted_messages])
        elif isinstance(messages, list):
            # Handle list of message objects
            if hasattr(messages[0], 'content'):
                prompt = "\n".join([f"{m.type.capitalize()}: {m.content}" for m in messages])
            else:
                # Handle list of dicts
                prompt = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in messages])
        else:
            prompt = str(messages)
            
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False
        }
        try:
            response = requests.post(f"{self.base_url}/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()
            return type("OllamaResponse", (), {"content": data["response"]})()
        except Exception as e:
            logger.error(f"Error calling Ollama API: {str(e)}")
            raise
