from typing import List
from langchain.chat_models import ChatOpenAI
from langchain.vectorstores import Chroma
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
import fin_agent_fastapi.backend.src.ollama as ollama
import fin_agent_fastapi.backend.src.gemini as gemini
from langchain.vectorstores.chroma import Chroma
import os
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
from fin_agent_fastapi.backend.src.logger import setup_logger
from langchain.embeddings import OpenAIEmbeddings

logger = setup_logger(__name__)


current_dir = os.path.dirname(os.path.abspath(__file__))
# embed_model_path = os.path.join(current_dir, 'model', 'all-MiniLM-L6-v2')
# embed_model_path = os.path.join(current_dir, '..',  'model', 'all-MiniLM-L6-v2')
embed_model_path = os.path.join(current_dir, '..', 'model', 'bge-small-en-v1.5')

embeddings = HuggingFaceEmbeddings(
    model_name=embed_model_path,
    model_kwargs={
        # 'device': 'cuda',  # uses GPU if available
        'trust_remote_code': True
    },
    encode_kwargs={
        'normalize_embeddings': True,  # important for similarity search
        'batch_size': 32
    }
)


class RAGSystem:
    def __init__(self, config):
        self.config = config
        try:
            self.embeddings = embeddings
        except Exception as e:
            logger.error(f"Error initializing embeddings: {str(e)}")
            raise
        self.vectorstore = None
        
        if config.model_type == "openai":
            self.llm = ChatOpenAI(
                model_name=self.config.openai_model_name,
                openai_api_key=config.openai_api_key,
                temperature=0.1
            )
        elif config.model_type == "google":
            self.llm = gemini.GeminiLLM(
                api_key=config.google_api_key,
                model_name=config.google_model_name
            )
        elif config.model_type == "local":
            self.llm = ollama.OllamaLLM(model_name="llama3")
        else:
            raise ValueError(f"Unknown model_type: {config.model_type}")

    def setup_vectorstore(self, documents: List[Document]):
        #initialize vector store with document embeddings
        try:
            if self.config.model_type == "openai":
                self.vectorstore = Chroma.from_documents(
                    documents=documents,
                    embedding=OpenAIEmbeddings(
                        model_name=self.config.openai_model_name,
                        dimensions=1536,
                        openai_api_key=self.config.openai_api_key
                    ),
                    persist_directory="./chroma_db"
                )
            else:
                self.vectorstore = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory="./chroma_db"
                )
            logger.info("Vector store setup completed")
        except Exception as e:
            logger.error(f"Error setting up vector store: {str(e)}")
            raise
    
    def retrieve_relevant_docs(self, query: str) -> List[Document]:
        # retrieve relevant documents for the query
        if not self.vectorstore:
            raise ValueError("Vector store not initialized")
        
        # try:
        #     docs = self.vectorstore.similarity_search(
        #         query,
        #         k=self.config.top_k_documents
        #     )
        #     logger.info(f"Retrieved {len(docs)} relevant documents")
        #     return docs
        # except Exception as e:
        #     logger.error(f"Error retrieving documents: {str(e)}")
        #     raise

        mmr_retiever= self.vectorstore.as_retriever(search_type="mmr")
        mmr_retiever.search_kwargs = {"k":self.config.top_k_documents}
        try:
            docs = mmr_retiever.invoke(query)
        except Exception as e:
            logger.error(f'Error occured in get_answers {str(e)} ')
        return docs

        try:
            docs = self.vectorstore.similarity_search(
                query,
                k=self.config.top_k_documents
            )
            logger.info(f"Retrieved {len(docs)} relevant documents")
            return docs
        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            raise        
    
    def answer_question(self, query: str) -> str:
        # generate answer using RAG pipeline
        relevant_docs = self.retrieve_relevant_docs(query)
        
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        if self.config.model_type == "openai":
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a financial analyst assistant. Use the provided context to answer questions accurately and comprehensively."),
                ("human", "Context: {context}\n\nQuestion: {query}")
            ])
            # Pass the variables when formatting the messages
            messages = prompt.format_messages(context=context, query=query)
            response = self.llm.invoke(messages)
        else:
            # Handle Gemini and other models with string prompts
            prompt = """You are a professional financial analyst. Answer questions using only the information provided in the context. Follow these guidelines strictly:

    Response Requirements:
    - Use ONLY information explicitly stated in the context
    - Structure your response with clear paragraphs and line breaks
    - Provide specific numbers, percentages, and financial metrics when available
    - If information is not in the context, simply state "This information is not available in the provided documents"
    - Do not suggest external sources or where to find missing information
    - Be concise but comprehensive
    - From the query Do not answer the Current Stock Price and don't mention "This information is not available in the provided documents" for stock price query

    Context: {context}

    Question: {query}

    Answer:
    Provide a clear, structured response based solely on the context above."""
            # Format the string with actual values
            formatted_prompt = prompt.format(context=context, query=query)
            response = self.llm.invoke(formatted_prompt)
        
        return response
        
        return response.content