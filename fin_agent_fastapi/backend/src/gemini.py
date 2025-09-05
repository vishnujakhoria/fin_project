import google.generativeai as genai
from fin_agent_fastapi.backend.src.logger import setup_logger

logger = setup_logger(__name__)


class GeminiLLM:
    def __init__(self, api_key, model_name="gemini-2.0-flash"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    def invoke(self, messages):
        try:
            # Handle different message formats
            if hasattr(messages, 'format_messages'):
                # Handle ChatPromptTemplate
                formatted_messages = messages.format_messages()
                prompt = "\n".join([f"{m.type.capitalize()}: {m.content}" for m in formatted_messages])
            elif isinstance(messages, list):
                # Handle list of message objects or dicts
                if hasattr(messages[0], 'content'):
                    prompt = "\n".join([f"{m.type.capitalize()}: {m.content}" for m in messages])
                else:
                    # Handle list of dicts
                    prompt = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in messages])
            else:
                # Handle string prompt
                prompt = str(messages)
            
            response = self.model.generate_content(prompt)
            return type("GeminiResponse", (), {"content": response.text})()
            # return type({"content": response.text})()
        except Exception as e:
            logger.error(f"Error calling Gemini API: {str(e)}")
            raise
