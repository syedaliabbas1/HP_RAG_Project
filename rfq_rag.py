# rag_system.py
import os
os.environ["USER_AGENT"] = "RAGApplication/1.0"
import pdfplumber
import camelot
import pandas as pd
import re
from typing import List, Dict, Tuple, Any
from pathlib import Path
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

class RFQRAG:
    def __init__(self, docs_dir: str = "docs/rfqs"):
        """
        Initialize RAG system with a directory containing RFQ PDF documents.
        
        Args:
            docs_dir (str): Path to directory containing PDF documents
        """
        self.docs_dir = docs_dir
        self.retriever = None
        self.rag_chain = None
        self.chat_history = []
        self.setup_rag_system()

    def _identify_table_type(self, df: pd.DataFrame) -> str:
        """
        Identify the type of table based on column names and content.
        
        Args:
            df (pd.DataFrame): DataFrame containing table data
            
        Returns:
            str: Table type
        """
        # Convert column names to string and join for analysis
        cols = [str(col).lower() for col in df.columns]
        cols_text = " ".join(cols)
        
        # Check for devices and storage table
        if any(term in cols_text for term in ["tier", "device", "storage", "nas", "hdd", "ssd"]):
            return "devices_and_storage"
        # Check for software and services table
        elif any(term in cols_text for term in ["software", "service", "professional", "anyware"]):
            return "additional_services"
        # Check for pricing/fees table
        elif any(term in cols_text for term in ["cost", "price", "fee", "qty", "total", "£", "$"]):
            return "pricing"
        else:
            return "general_info"

    def extract_content_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text and tables from a PDF file using pdfplumber for text and camelot for tables.
        
        Args:
            pdf_path (str): Path to PDF file
            
        Returns:
            str: Combined extracted text and table content from PDF
        """
        try:
            text_content = ""
            tables_data = []

            # Extract text outside tables with pdfplumber
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    # Get table boundaries
                    table_bboxes = [table.bbox for table in page.find_tables()]
        
                    # Extract text outside tables
                    text = page.extract_text(x_tolerance=2, y_tolerance=2, tables=table_bboxes)
                    if text:
                        text_content += text + "\n"
            
            # Find the cutoff point in the text content
            cutoff_marker = "Services are comprised of the following:"
            if cutoff_marker in text_content:
                # Split at the marker and keep only the content before it (plus the marker itself)
                parts = text_content.split(cutoff_marker, 1)
                text_content = parts[0] + cutoff_marker
            
            
            # Get total page count for table extraction
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = len(pdf.pages)
                
            # Process each page for tables
            for page_num in range(1, total_pages + 1):
                try:
                    # Read tables from the current page
                    tables = camelot.read_pdf(pdf_path, pages=str(page_num))
                    
                    if tables and tables.n > 0:
                        for table_num, table in enumerate(tables):
                            # Convert the table to DataFrame
                            df = table.df
                            
                            # Handle header row if present
                            if not df.empty:
                                # Use first row as header and drop it
                                df = (
                                    df.rename(columns=df.iloc[0])
                                    .drop(df.index[0])
                                    .reset_index(drop=True)
                                )
                                
                                # Clean up newlines in data
                                df = df.apply(lambda x: x.str.replace('\n', ' ') if x.dtype == 'object' else x)
                                
                                # Clean up column names to be valid
                                df.columns = [
                                    re.sub(r'[^a-zA-Z0-9_]', '', col.replace('\n', ' ').replace(' ', '_'))
                                    for col in df.columns
                                ]
                                
                                # Remove empty columns
                                df = df.dropna(axis=1, how='all')
                                
                                # Identify table type
                                table_type = self._identify_table_type(df)
                                
                                # Convert DataFrame to text representation for vector storage
                                table_text = f"--- TABLE NUMBER {table_num+1} ({table_type}) ---\n"
                                
                                # Add headers
                                headers = " | ".join([str(col) for col in df.columns])
                                table_text += headers + "\n"
                                
                                # Add separator
                                table_text += "-" * len(headers) + "\n"
                                
                                # Add rows
                                for _, row in df.iterrows():
                                    row_text = " | ".join([str(val) if pd.notna(val) else "" for val in row])
                                    table_text += row_text + "\n"
                                
                                table_text += "--- END TABLE ---\n"
                                
                                # Store table data as text
                                tables_data.append(table_text)
                except Exception as table_err:
                    print(f"Error extracting tables from page {page_num} of {pdf_path}: {str(table_err)}")
            
            # Combine text content and table data
            combined_content = text_content + "\n" + "\n".join(tables_data)
           
            return combined_content
            
        except Exception as e:
            print(f"Error processing {pdf_path}: {str(e)}")
            return ""

    def _extract_key_metadata(self, text: str) -> Dict[str, str]:
        """
        Extract key metadata from RFQ text.
        
        Args:
            text (str): Text content
            
        Returns:
            Dict[str, str]: Extracted metadata
        """
        metadata = {}
        
        # Extract customer name
        customer_match = re.search(r"(?i)Customer Name[:\s]+([^\n]+)", text)
        if customer_match:
            metadata["customer_name"] = customer_match.group(1).strip()
        
        # Extract contract duration
        duration_match = re.search(r"Contract duration:\s*(\d+)\s*\(Months\)", text)
        if duration_match:
            metadata["contract_duration"] = duration_match.group(1)
        
        # Extract monthly fee
        fee_match = re.search(r"pay HP per month in GBP at £([\d,]+\.\d+)", text)
        if fee_match:
            metadata["monthly_fee"] = fee_match.group(1)
        
        return metadata

    def load_documents(self) -> List[Document]:
        """
        Load documents from local PDF files.
        
        Returns:
            List[Document]: Text documents
        """
        text_documents = []
        pdf_files = list(Path(self.docs_dir).glob("*.pdf"))
        
        if not pdf_files:
            raise ValueError(f"No PDF files found in {self.docs_dir}")
            
        for pdf_path in pdf_files:
            try:
                text_content = self.extract_content_from_pdf(str(pdf_path))
                
                # Extract metadata from text
                metadata = self._extract_key_metadata(text_content)
                metadata["source"] = str(pdf_path.name)
                
                if text_content.strip():  # Only add if text was successfully extracted
                    doc = Document(
                        page_content=text_content,
                        metadata=metadata
                    )
                    text_documents.append(doc)
                
            except Exception as e:
                print(f"Error loading {pdf_path.name}: {str(e)}")
                
        if not text_documents:
            raise ValueError("No documents were successfully loaded")
            
        return text_documents

    def split_documents(self, docs_list: List[Document]) -> List[Document]:
        """Split text documents into chunks"""
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=500,
            chunk_overlap=20
        )
        return text_splitter.split_documents(docs_list)

    def create_vectorstore(self, doc_splits: List[Document], 
                          collectionName: str = "rfq_text") -> Chroma:
        """Create Chroma vector store from document chunks"""
        embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(
            documents=doc_splits,
            embedding=embedding_model,
            persist_directory=None,
            collection_name=collectionName
        )
        return vectorstore

    def setup_rag_chain(self):
        """Set up the RAG chain with prompt template and LLM"""
        prompt = PromptTemplate(
            template="""You are an expert assistant for analyzing RFQ (Request for Quote) documents.
            Use the following information from RFQ documents to answer the question accurately.
            Pay special attention to pricing information, contract terms, and service specifications.
            If tabular data is provided, use it to extract precise figures and details.
            If you don't know the answer, just say that you don't know.
            Include the source document name in your answer when possible.
            
            Question: {question}
            
            Content:
            {text_documents}
            
            Answer:
            """,
            input_variables=["question", "text_documents"],
        )
        
        llm = ChatOllama(
            model="llama3.1:8b",
            temperature=0.1,
            num_predict=512,
        )
        
        return prompt | llm | StrOutputParser()

    def setup_rag_system(self):
        """Initialize the complete RAG system"""
        try:
            # Load documents with both text and table content
            docs = self.load_documents()
            
            # Split documents
            doc_splits = self.split_documents(docs)
            
            # Create vector store
            vectorstore = self.create_vectorstore(doc_splits, "rfq_content")
            
            # Create retriever
            self.retriever = vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )
            
            # Setup RAG chain
            self.rag_chain = self.setup_rag_chain()
        except Exception as e:
            print(f"Error setting up RAG system: {str(e)}")
            raise

    def get_ans(self, question: str) -> str:
        """Get answer for a given question by retrieving relevant content"""
        try:
            # Retrieve relevant documents
            documents = self.retriever.invoke(question)
            doc_texts = "\n".join([
                f"[From {doc.metadata.get('source', 'Unknown')}]: {doc.page_content}"
                for doc in documents
            ])
            
            # Generate answer using text and table information
            answer = self.rag_chain.invoke({
                "question": question, 
                "text_documents": doc_texts
            })
            
            # Save to chat history
            self.chat_history.append({
                "question": question, 
                "answer": answer,
            })
            
            return answer
        except Exception as e:
            return f"Error processing question: {str(e)}"

    def get_chat_metrics(self) -> List[List]:
        """Get metrics about the chat history"""
        
        metrics = []
        for idx, interaction in enumerate(self.chat_history, 1):
            
            metrics.append([
                idx,
                interaction["question"][:50] + "..." if len(interaction["question"]) > 50 else interaction["question"],
                len(interaction["answer"].split()),  # Word count of answer
                len(interaction["answer"]),  # Character count
            ])
        
        return metrics

