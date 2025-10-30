import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
from langchain.docstore.document import Document
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from rfq_rag import RFQRAG


@patch("rfq_rag.pdfplumber.open")
def test_extract_content_from_pdf(mock_pdfplumber):
    """Test extracting content from PDF files."""
    mock_pdf = MagicMock()
    mock_pdf.pages = [MagicMock()]
    mock_pdf.pages[0].extract_text.return_value = "Customer Name: Acme Corp\nContract duration: 12 (Months)"
    mock_pdfplumber.return_value.__enter__.return_value = mock_pdf

    rfq_rag = RFQRAG()
    text = rfq_rag.extract_content_from_pdf("dummy.pdf")
    assert "Customer Name: Acme Corp" in text
    assert "Contract duration: 12 (Months)" in text


def test_identify_table_type():
    """Test table type identification logic."""
    rfq_rag = RFQRAG()
    df = pd.DataFrame({"Device": ["SSD"], "Capacity": ["1TB"]})
    assert rfq_rag._identify_table_type(df) == "devices_and_storage"

    df = pd.DataFrame({"Software": ["Windows"], "License": ["1 year"]})
    assert rfq_rag._identify_table_type(df) == "additional_services"


def test_extract_key_metadata():
    """Test extracting metadata from text."""
    rfq_rag = RFQRAG()
    text = """Customer Name: Acme Corp
    Contract duration: 12 (Months)
    pay HP per month in GBP at £999.99"""
    metadata = rfq_rag._extract_key_metadata(text)

    assert metadata["customer_name"] == "Acme Corp"
    assert metadata["contract_duration"] == "12"
    assert metadata["monthly_fee"] == "999.99"


@patch("rfq_rag.Path.glob")
@patch("rfq_rag.RFQRAG.extract_content_from_pdf", return_value="Sample text")
def test_load_documents(mock_extract_content, mock_glob):
    """Test document loading from PDFs."""
    from pathlib import Path
    mock_pdf_paths = [Path("sample1.pdf"), Path("sample2.pdf")]
    mock_glob.return_value = mock_pdf_paths

    rfq_rag = RFQRAG()
    docs = rfq_rag.load_documents()

    assert len(docs) == 2
    assert all(isinstance(doc, Document) for doc in docs)

    for doc in docs:
        assert "source" in doc.metadata
        assert doc.metadata["source"].endswith(".pdf")


@patch("rfq_rag.RecursiveCharacterTextSplitter.split_documents")
def test_split_documents(mock_split):
    """Test document splitting functionality."""
    mock_split.return_value = [Document(page_content="Chunk1"), Document(page_content="Chunk2")]
    rfq_rag = RFQRAG()
    docs = [Document(page_content="Full document text")]
    split_docs = rfq_rag.split_documents(docs)

    assert len(split_docs) == 2


@patch("rfq_rag.HuggingFaceEmbeddings")
@patch("rfq_rag.Chroma.from_documents")
def test_create_vectorstore(mock_chroma, mock_embeddings):
    """Test vector store creation."""
    rfq_rag = RFQRAG()
    mock_chroma.assert_called_once()


@patch("rfq_rag.RFQRAG.setup_rag_chain")
def test_setup_rfq_rag(mock_setup_rag_chain):
    """Test setting up the full RAG system."""
    with patch("rfq_rag.RFQRAG.load_documents", return_value=[Document(page_content="Text")]), \
         patch("rfq_rag.RFQRAG.split_documents", return_value=[Document(page_content="Chunk")]), \
         patch("rfq_rag.RFQRAG.create_vectorstore") as mock_create_vectorstore:

        rfq_rag = RFQRAG()
        assert rfq_rag.retriever is not None
        assert rfq_rag.rag_chain is not None
        mock_create_vectorstore.assert_called_once()


@patch.object(RFQRAG, "setup_rag_system")
def test_get_ans(mock_setup):
    """Test the RAG answering functionality."""
    rfq_rag = RFQRAG()

    rfq_rag.retriever = MagicMock()
    rfq_rag.rag_chain = MagicMock()

    rfq_rag.retriever.invoke.return_value = [
        Document(page_content="Relevant content", metadata={"source": "test.pdf"})
    ]
    rfq_rag.rag_chain.invoke.return_value = "Sample answer"

    answer = rfq_rag.get_ans("What is the contract duration?")

    assert answer == "Sample answer"
    assert len(rfq_rag.chat_history) == 1


def test_get_chat_metrics():
    """Test chat history metrics calculation."""
    rfq_rag = RFQRAG()
    rfq_rag.chat_history = [
        {"question": "What is the price?", "answer": "The price is $1000.", "sources": ["doc1.pdf"]},
        {"question": "What is the duration?", "answer": "12 months", "sources": ["doc1.pdf", "doc2.pdf"]},
    ]
    metrics = rfq_rag.get_chat_metrics()

    assert len(metrics) == 2
    assert metrics[0][1] == "What is the price?"
    assert metrics[1][2] == 2


@patch("rfq_rag.Path.glob", return_value=[])
def test_load_documents_no_pdfs(mock_glob):
    """Test behavior when no PDFs are found."""
    with pytest.raises(ValueError):
        RFQRAG().load_documents()


def test_metadata_extraction_incomplete_text():
    """Test metadata extraction with incomplete text."""
    rfq_rag = RFQRAG()
    text = "Partial information"
    metadata = rfq_rag._extract_key_metadata(text)
    assert metadata == {}


def test_table_type_unknown():
    """Test table type for unrecognized tables."""
    rfq_rag = RFQRAG()
    df = pd.DataFrame({"Random Column": ["Value"]})
    assert rfq_rag._identify_table_type(df) == "general_info"


def test_document_splitting_large_document():
    """Test document splitting with a large document."""
    large_doc = Document(page_content="x" * 10000)
    rfq_rag = RFQRAG()
    split_docs = rfq_rag.split_documents([large_doc])
    assert len(split_docs) > 1


def test_retriever_multiple_sources():
    """Test retriever with multiple document sources."""
    mock_docs = [
        Document(page_content="First source content", metadata={"source": "doc1.pdf"}),
        Document(page_content="Second source content", metadata={"source": "doc2.pdf"})
    ]
    with patch("rfq_rag.RFQRAG.load_documents", return_value=mock_docs):
        rfq_rag = RFQRAG()
        assert len(rfq_rag.retriever.get_relevant_documents("query")) > 0


def test_rag_chain_prompt_template():
    """Test RAG chain prompt template construction."""
    rfq_rag = RFQRAG()
    prompt = rfq_rag.setup_rag_chain().first.template
    assert "{question}" in prompt
    assert "{text_documents}" in prompt


def test_get_ans_complex_query():
    """Test complex query answering."""
    rfq_rag = RFQRAG()
    rfq_rag.retriever = MagicMock()
    rfq_rag.rag_chain = MagicMock()

    rfq_rag.retriever.invoke.return_value = [
        Document(page_content="Detailed technical specifications", metadata={"source": "tech_doc.pdf"})
    ]
    rfq_rag.rag_chain.invoke.return_value = "Comprehensive technical answer"

    answer = rfq_rag.get_ans("Provide detailed technical specifications")
    assert answer is not None


def test_custom_docs_directory():
    """Test initialization with custom documents directory."""
    custom_dir = "docs/rfqs"
    rfq_rag = RFQRAG(docs_dir=custom_dir)
    assert rfq_rag.docs_dir == custom_dir