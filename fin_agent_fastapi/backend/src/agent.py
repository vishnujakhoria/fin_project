# financial analyst agent

import io
import os
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from collections import defaultdict
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
from typing_extensions import TypedDict
from openai import OpenAI
import whisper
from gtts import gTTS
import tempfile
import fin_agent_fastapi.backend.src.rag as rag
import fin_agent_fastapi.backend.src.queryAnalyser as qa
import fin_agent_fastapi.backend.src.stockPrice as stock
from fin_agent_fastapi.backend.src.logger import setup_logger

logger = setup_logger(__name__)

os.environ["ANONYMIZED_TELEMETRY"] = "False"

class ConversationManager:
    # manages conversation history for each session
    def __init__(self):
        self.sessions = defaultdict(list)  # session_id -> list of messages

    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        return self.sessions[session_id]

    def append_message(self, session_id: str, role: str, content: str):
        self.sessions[session_id].append({"role": role, "content": content})

    def clear_history(self, session_id: str):
        self.sessions[session_id] = []

# instantiate globally (or inject as dependency)
conversation_manager = ConversationManager()

@dataclass
class Config:
    # configuration class for api keys and settings
    openai_api_key: str = ""
    alpha_vantage_api_key: str = ""
    local_model_path: str = ""  # for local models like llama
    model_type: str = "local"  # "openai" or "local" or "google"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k_documents: int = 5
    openai_model_name: str = "gpt-3.5-turbo",
    google_api_key: str = ""
    google_model_name: str = "gemini-2.0-flash"

# define state schema for langgraph
class AgentState(TypedDict):
    # state structure for the langgraph agent
    messages: List[Dict[str, Any]]
    query: str
    needs_rag: bool
    needs_stock_data: bool
    stock_symbol: Optional[str]
    rag_results: Optional[str]
    stock_data: Optional[Dict[str, Any]]
    final_response: Optional[str]

class FinancialAnalystAgent:
    # main langgraph agent orchestrating all tools

    def __init__(self, config: Config):
        self.config = config
        self.rag_system = rag.RAGSystem(config)
        self.stock_tool = stock.StockDataTool(config)
        self.query_analyzer = qa.QueryAnalyzer(config)
        self.graph = None
        self._build_graph()

    def initialize_rag(self, documents: List[Document]):
        # initialize rag system with documents
        logger.info("Initializing RAG system...")
        self.rag_system.setup_vectorstore(documents)
        logger.info("RAG system initialized successfully")

    def _build_graph(self):
        # build the langgraph workflow with conditional routing

        def analyze_query_node(state: AgentState) -> AgentState:
            # analyze user query to determine required tools
            query = state["query"]
            analysis = self.query_analyzer.analyze_query(query)

            # update state with analysis results
            state["needs_rag"] = analysis["needs_rag"]
            state["needs_stock_data"] = analysis["needs_stock_data"]
            state["stock_symbol"] = analysis["stock_symbol"]

            logger.info(f"Query analysis: RAG={analysis['needs_rag']}, Stock={analysis['needs_stock_data']}, Symbol={analysis['stock_symbol']}")
            logger.info(f"Reasoning: {analysis.get('reasoning', 'N/A')}")
            return state

        def rag_node(state: AgentState) -> AgentState:
            # process rag if needed
            if state.get("needs_rag"):
                try:
                    logger.info("Executing RAG pipeline...")
                    rag_result = self.rag_system.answer_question(state["query"])
                    # state["rag_results"] = rag_result
                    state["rag_results"] = rag_result.content
                    logger.info("RAG processing completed successfully")
                except Exception as e:
                    logger.error(f"RAG processing error: {str(e)}")
                    state["rag_results"] = f"Document analysis unavailable: {str(e)}"
            else:
                logger.info("Skipping RAG processing - not needed for this query")
            return state

        def stock_data_node(state: AgentState) -> AgentState:
            # fetch stock data if needed
            if state.get("needs_stock_data") and state.get("stock_symbol"):
                try:
                    logger.info(f"Fetching stock data for {state['stock_symbol']}...")
                    stock_data = self.stock_tool.get_stock_price(state["stock_symbol"])
                    state["stock_data"] = stock_data
                    if "error" not in stock_data:
                        logger.info("Stock data fetched successfully")
                    else:
                        logger.warning(f"Stock data error: {stock_data['error']}")
                except Exception as e:
                    logger.error(f"Stock data error: {str(e)}")
                    state["stock_data"] = {"error": str(e)}
            else:
                logger.info("Skipping stock data - not needed for this query")
            return state

        def synthesize_response_node(state: AgentState) -> AgentState:
            # synthesize final response from all available data
            response_parts = []
            query_type = "unknown"

            rag = state.get("rag_results")
            stock = state.get("stock_data")

            # has_rag = bool(rag and rag.content and "unavailable" not in rag.content.lower())
            # has_stock = bool(stock and stock.content and "error" not in stock.lower())
            has_rag = state.get("rag_results") and "unavailable" not in state.get("rag_results", "")
            has_stock = state.get("stock_data") and "error" not in state.get("stock_data", {})

            # determine query type for better response formatting
            if has_rag and has_stock:
                query_type = "hybrid"
            elif has_rag:
                query_type = "rag_only"
            elif has_stock:
                query_type = "stock_only"

            logger.info(f"Synthesizing {query_type} response")

            # add rag results
            if has_rag:
                if query_type == "hybrid":
                    response_parts.append(f"Document Analysis:\n{state['rag_results']}")
                else:
                    response_parts.append(state['rag_results'])

            # add stock data
            if has_stock:
                stock_info = state["stock_data"]
                if query_type == "hybrid":
                    stock_header = f"Current Market Data ({stock_info.get('symbol', 'N/A')})"
                else:
                    stock_header = f"{stock_info.get('symbol', 'N/A')} Stock Information:"

                stock_text = f"""{stock_header}
• Price: ${stock_info.get('price', 0):.2f}
• Change: {stock_info.get('change', 0):+.2f} ({stock_info.get('change_percent', '0%')})
• Volume: {stock_info.get('volume', 0):,}
• Latest Trading Day: {stock_info.get('latest_trading_day', 'N/A')}"""
                response_parts.append(stock_text)

            # generate final response
            if response_parts:
                if query_type == "hybrid":
                    # for hybrid queries, add a brief summary
                    final_response = "\n".join(response_parts)
                    final_response += f"\nSummary: This analysis combines both fundamental research and current market data to provide a comprehensive view in response to your query."
                else:
                    final_response = "\n\n".join(response_parts)

                state["final_response"] = final_response
            else:
                # enhanced fallback with specific guidance
                state["final_response"] = self._generate_fallback_response(state)

            return state

        # conditional routing functions
        def should_continue_to_rag(state: AgentState) -> str:
            # route to rag node if needed
            return "rag_processing" if state.get("needs_rag") else "stock_data"

        def should_continue_to_stock(state: AgentState) -> str:
            # route to stock node if needed, otherwise synthesize
            return "stock_data" if state.get("needs_stock_data") else "synthesize"

        # build the graph with proper conditional routing
        workflow = StateGraph(AgentState)

        # add nodes
        workflow.add_node("analyze_query", analyze_query_node)
        workflow.add_node("rag_processing", rag_node)
        workflow.add_node("stock_data", stock_data_node)
        workflow.add_node("synthesize", synthesize_response_node)

        # add conditional edges for smart routing
        workflow.set_entry_point("analyze_query")
        workflow.add_conditional_edges(
            "analyze_query",
            should_continue_to_rag,
            {
                "rag_processing": "rag_processing",
                "stock_data": "stock_data"
            }
        )
        workflow.add_conditional_edges(
            "rag_processing",
            should_continue_to_stock,
            {
                "stock_data": "stock_data",
                "synthesize": "synthesize"
            }
        )
        workflow.add_edge("stock_data", "synthesize")
        workflow.add_edge("synthesize", END)

        self.graph = workflow.compile()
        logger.info("LangGraph workflow built successfully with conditional routing")

    def _generate_fallback_response(self, state: AgentState) -> str:
        # generate helpful fallback response when tools fail
        query = state.get("query", "")

        return f"""I understand you're asking: "{query}"

I wasn't able to retrieve the specific information needed to answer this question. Here's what might help:

**For document-based questions** (business analysis, financial reports, etc.):
• Ensure financial documents (10-K filings, annual reports) have been uploaded to the system
• Try rephrasing with terms like "risk factors," "revenue segments," or "business strategy"

**For market data questions** (stock prices, trading info, etc.):
• Verify that the stock API is properly configured
• Make sure you're using valid stock symbols (NVDA, AAPL, MSFT, etc.)
• Try asking for "current stock price for [SYMBOL]"

**For comprehensive analysis**:
• Ask questions that combine both aspects: "What's NVIDIA's data center strategy and current stock performance?"

Would you like to rephrase your question or need help with system configuration?"""

    def generate_audio(self, text):
        if self.config.model_type == "openai":
            try:
                client = OpenAI(api_key=self.config.openai_api_key)

                response = client.audio.speech.create(
                    model="tts-1",
                    voice="alloy",
                    input=text
                )
                return response.content  # returns bytes
            except Exception as e:
                logger.error(f"Error generating audio: {str(e)}")
                return f"Audio generation failed: {str(e)}".encode('utf-8')
        else:  # for local models or gemini
            try:
                tts = gTTS(text=text, lang="en")
                # save to BytesIO buffer
                audio_buffer = io.BytesIO()
                tts.write_to_fp(audio_buffer)
                audio_buffer.seek(0)

                return audio_buffer.getvalue()  # returns bytes
            except Exception as e:
                logger.error(f"Error generating audio: {str(e)}")
                return f"Audio generation failed: {str(e)}".encode('utf-8')

    def process_query(self, query: str, session_id: str = "default") -> str:
        # process user query through the agent, maintaining context
        # retrieve conversation history
        history = conversation_manager.get_history(session_id)
        # add current user query to history
        conversation_manager.append_message(session_id, "user", query)

        initial_state: AgentState = {
            "messages": history.copy(),
            "query": query,
            "needs_rag": False,
            "needs_stock_data": False,
            "stock_symbol": None,
            "rag_results": None,
            "stock_data": None,
            "final_response": None,
        }

        try:
            result = self.graph.invoke(initial_state)
            response = result["final_response"]
            conversation_manager.append_message(session_id, "assistant", response)
            return response
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            error_response = f"I encountered an error while processing your request: {str(e)}"
            conversation_manager.append_message(session_id, "assistant", error_response)
            return error_response

    def process_voice_query(self, audio_content, session_id: str = "default") -> str:
        # process user query through the agent, maintaining context
        try:
            if self.config.model_type == "openai":
                client = OpenAI(api_key=self.config.openai_api_key)
                audio_file = io.BytesIO(audio_content)
                audio_file.name = "audio.wav"  # set filename attribute
                transcript = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    response_format="text"
                )
                query = transcript
            else:  # model is "ollama" or "gemini"
                model = whisper.load_model("base")
                # save audio content to temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
                    temp_file.write(audio_content)
                    temp_file_path = temp_file.name
                # transcribe using file path
                transcript = model.transcribe(temp_file_path, language="en")
                query = transcript["text"]  # note: transcript is a dict, not string
                # clean up temporary file
                os.unlink(temp_file_path)
        except Exception as e:
            return {"error": str(e)}, 500

        history = conversation_manager.get_history(session_id)
        # add current user query to history
        conversation_manager.append_message(session_id, "user", query)

        initial_state: AgentState = {
            "messages": history.copy(),
            "query": query,
            "needs_rag": False,
            "needs_stock_data": False,
            "stock_symbol": None,
            "rag_results": None,
            "stock_data": None,
            "final_response": None,
        }

        try:
            result = self.graph.invoke(initial_state)
            response = result["final_response"]
            conversation_manager.append_message(session_id, "assistant", response)

            # generate tts audio
            tts_audio_bytes = self.generate_audio(response)  # returns bytes

            return {
                "response": response,
                "audio_bytes": tts_audio_bytes  # direct bytes
            }
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            error_response = f"I encountered an error while processing your request: {str(e)}"
            conversation_manager.append_message(session_id, "assistant", error_response)
            return error_response
