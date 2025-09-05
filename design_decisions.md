High-Level Design and Architectural Choices
1. Agent Architecture (LangGraph Core)
Used LangGraph as the orchestration layer, which is excellent for this use case because:

Graph-based workflow: Enables decision tree for tool selection
State management: Maintains context across multiple tool calls
Conditional routing: Can intelligently decide whether to use RAG, stock API, or both
Error handling: Built-in retry and fallback mechanisms

2. Model Flexibility
Used dual-model approach (OpenAI/Google) as I don't have openAI key.
Infact I have implemented code for Ollama also and used llama3.2 model while development.

API abstraction: Allows switching between providers without code changes
Cost optimization: Google's free tier for development/testing
Fallback strategy: Can implement provider failover if needed

3. Tool Design
RAG Tool
Document processing: PDF parsing with intelligent chunking
Vector storage: Local vector DB (likely ChromaDB/Supabase)
Retrieval strategy: Semantic search for relevant document sections (used MMR)

Stock Price Tool:
Real-time data: External API integration for current/historical prices (ALPHA_VANTAGE_API_KEY)

4. Voice Integration
Have implemented real-time voice. User can use microphone to input queries and get responses in audio format.
Voice input/output: Uses Gradio's built-in support for voice (Used Whisper local model)
Speech-to-Text: Converts live microphone input to text query (user gTTS library)

Speech-to-Text: Live microphone input → text query
Text-to-Speech: Agent response → audio playback & text


5. UI Design Choices
Dual input modes: Text and voice for accessibility
Configuration upfront: Model selection before processing

6. Deployment strategy
Used FastAPI for backend API, which is lightweight and performant.
Gradio for UI, which is easy to set up and provides built-in support for voice input
Dockerized for easy deployment and scalability.