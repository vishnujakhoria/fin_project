from typing import List
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Configure logging
from fin_agent_fastapi.backend.src.logger import setup_logger

logger = setup_logger(__name__)

class DocumentProcessor:
    #Handles PDF loading, parsing, and chunking
    def __init__(self, config):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            length_function=len,
            separators=[
                "\n\n\n", "\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""
            ],
            keep_separator=True  # to preserve context
        )
    
    def chunk_document(self, text: str) -> List[Document]:
        #Split document into chunks suitable for RAG
        chunks = self.text_splitter.split_text(text)
        documents = []
        for i, chunk in enumerate(chunks):
            doc = Document(
                page_content=chunk,
                metadata={
                    "chunk_id": i,
                    "source": "uploaded_document",
                    "chunk_size": len(chunk)
                }
            )
            documents.append(doc)
        
        logger.info(f"Created {len(documents)} document chunks")
        return documents