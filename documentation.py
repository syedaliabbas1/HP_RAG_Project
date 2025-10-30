from typing import List, Dict, Tuple
from pathlib import Path
import difflib
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import pdfplumber
import pandas as pd

class Documentation:
    def __init__(self, docs_dir: str = "docs/documentation"):
        self.docs_dir = docs_dir
        self.retriever = None
        self.rag_chain = None
        self.chunking_size = 500
        self.overlap_size = 20
        self.setup_completed = False
        self.chat_history = []

        

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        try:
            extracted_text = []

            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()  # Extract text from the page
                    extracted_text.append(text if text else "")

                    # Extract tables from the page
                    tables = page.extract_tables()
                    for table_idx, table in enumerate(tables):
                        df = pd.DataFrame(table)  # Convert table data into a DataFrame
                        table_text = df.to_string(index=False, header=False)
                        extracted_text.append(f"\n--- Table {table_idx+1} ---\n{table_text}\n")

            return "\n".join(extracted_text)  # Combine extracted text and tables into a single string

        except Exception as e:
            print(f"Error processing {pdf_path}: {str(e)}")
            return ""



    def load_documents(self) -> Dict[str, List[Tuple[str, str]]]:
        # Load and store multiple versions of each document.

        pdf_files = sorted(Path(self.docs_dir).glob("*.pdf"))  # Sort by name
        doc_versions = {}

        for pdf_path in pdf_files:
            doc_name, version = self.extract_doc_name_and_version(pdf_path.stem)
            text = self.extract_text_from_pdf(str(pdf_path))
            if text.strip():
                if doc_name not in doc_versions:
                    doc_versions[doc_name] = [("v0", "")]  # Add a blank v0 if not already present
                doc_versions[doc_name].append((version, text))  # Store versioned text
        
        return doc_versions



    def extract_doc_name_and_version(self, filename: str) -> Tuple[str, str]:
        # Extracts the base name and version from a filename (e.g., doc_v1.pdf -> doc, v1).

        parts = filename.rsplit("_", 1)
        return (parts[0], parts[1] if len(parts) > 1 else "v1")
    


    def normalise_text(self, text: str) -> str:
        # Normalise text by removing trailing spaces, converting tabs, and standardising line endings.

        return "\n".join(line.rstrip().replace("\t", " ") for line in text.splitlines())



    def compare_versions(self, old_text: str, new_text: str) -> str:
        # Compare two versions of a document and return the differences.

        diff = difflib.ndiff(self.normalise_text(old_text).splitlines(), self.normalise_text(new_text).splitlines())

        # Filter out lines that start with "?"
        filtered_diff = [line for line in diff if not line.startswith("?")]

        # Keep the full new text, but mark additions and deletions
        marked_text = "\n".join(filtered_diff)

        return marked_text



    def process_versions(self, doc_versions: Dict[str, List[Tuple[str, str]]]) -> List[Document]:
        # Process and compare different document versions.

        documents = []

        for doc_name, versions in doc_versions.items():
            versions.sort()  # Ensure versions are in order
            for i in range(len(versions) - 1):
                # Compute differences between versions
                old_version, old_text = versions[i]
                new_version, new_text = versions[i + 1]
                differences = self.compare_versions(old_text, new_text)

                # Split the differences into smaller chunks
                text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                    chunk_size=self.chunking_size, chunk_overlap=self.overlap_size  # Configure chunking size and overlap size
                )
                split_chunks = text_splitter.split_text(differences)

                # Annotate chunks with relevant information and metadata
                for idx, chunk in enumerate(split_chunks):
                    enhanced_chunk = (
                        f"Document: {doc_name}\nVersion Change: {old_version} → {new_version}\nChunk {idx+1}\n{chunk}\n\
                            Version-related keywords: {old_version}, {new_version}, {doc_name}, {doc_name} {old_version}, {doc_name} {new_version}"
                    )

                    # Store chunks as Document objects for compatability with database
                    doc = Document(
                        page_content=enhanced_chunk,
                        metadata={"source": doc_name, "old_version": old_version, "new_version": new_version}
                    )
                    documents.append(doc)
        
        return documents



    def create_vectorstore(self, doc_splits: List[Document]):
        # Create Chroma vector store from document chunks

        embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(
            documents=doc_splits,
            embedding=embedding_model,
            persist_directory=None,
            collection_name="documentation_collection"
        )
        return vectorstore



    def setup_rag_chain(self):
        # Set up the RAG chain with prompt template and LLM

        prompt = PromptTemplate(
            template="""You are an assistant that helps analyze changes between different versions of documents.
            Use the following detected differences to answer questions.
            Lines beginning with a "+" symbol denote lines that were added.
            Lines beginning with a "-" symbol denote lines that were deleted.
            Lines beginning with symbols other than "+" and "-" were unchanged.
            
            Question: {question}
            Differences: {documents}
            Answer:
            """,
            input_variables=["question", "documents"],
        )
        
        llm = ChatOllama(model="llama3.1:8b", temperature=0)
        
        return prompt | llm | StrOutputParser()



    def setup_rag_system(self):
        # Initialise the RAG system

        try:
            # Load document versions from storage
            doc_versions = self.load_documents()

            # Process the loaded documents to extract version differences
            processed_docs = self.process_versions(doc_versions)

            # Create a vector store for document retrieval
            vectorstore = self.create_vectorstore(processed_docs)

            # Configure the retriever using similarity search with top 4 matches
            self.retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

            # Set up the RAG chain
            self.rag_chain = self.setup_rag_chain()

            # Mark setup as complete
            self.setup_completed = True
        except Exception as e:
            print(f"Error setting up RAG system: {str(e)}")
            raise
    


    def reset(self):
        # Reset the object's attributes
        self.setup_completed = False
        self.retriever = None
        self.rag_chain = None
        try:
            # Delete all contents in the Chroma vector database
            vectorstore = Chroma(persist_directory=None, collection_name="documentation_collection")
            vectorstore.delete_collection()
        except Exception as e:
            print(f"Error clearing Chroma database: {str(e)}")



    def get_answer(self, question: str) -> str:
        # Retrieve an answer about changes in document versions.

        if self.setup_completed == False:
            return "You have not provided any documents. Please upload your documents before asking any questions."
        else:
            try:
                # Retrieve relevant documents based on the question
                documents = self.retriever.invoke(question)

                # Format retrieved document changes for context
                doc_texts = "\n".join([
                    f"[Changes from {doc.metadata.get('old_version')} to {doc.metadata.get('new_version')} in \
                        {doc.metadata.get('source')}]:\n{doc.page_content}"
                    for doc in documents
                ])

                # Generate an answer using the RAG pipeline
                answer = self.rag_chain.invoke({"question": question, "documents": doc_texts})

                # Store question-answer pair in chat history
                self.chat_history.append({"question": question, "answer": answer})

                return answer
            except Exception as e:
                return f"Error processing question: {str(e)}"
            

            
    def get_chat_metrics(self) -> List[List]:
        # Get metrics about the chat history
        
        metrics = []

        for idx, interaction in enumerate(self.chat_history, 1):
            metrics.append([
                idx,
                # Truncate long questions for readability
                interaction["question"][:50] + "..." if len(interaction["question"]) > 50 else interaction["question"],
                len(interaction["answer"].split()),  # Word count of answer
                len(interaction["answer"])  # Character count of answer
            ])
        
        # Return the compiled metrics
        return metrics


