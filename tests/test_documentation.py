import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
import pdfplumber
import pandas as pd

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from documentation import Documentation

@pytest.fixture
def doc_system():
    # Fixture to provide a fresh Documentation instance for each test.
    return Documentation(docs_dir="test_docs")

@patch("pdfplumber.open")  # Mocking pdfplumber.open
def test_extract_text_from_pdf(mock_pdfplumber_open):
    # Create a mock PDF document with a mock page
    mock_pdf = MagicMock()
    mock_page = MagicMock()

    # Mock text extraction
    mock_page.extract_text.return_value = "Mock PDF Text"

    # Mock table extraction (empty for this test)
    mock_page.extract_tables.return_value = []

    # Set up the mock PDF to return the mock page
    mock_pdf.pages = [mock_page]
    mock_pdfplumber_open.return_value.__enter__.return_value = mock_pdf  # Mock context manager behavior

    doc_system = Documentation()
    result = doc_system.extract_text_from_pdf("fake.pdf")

    assert result == "Mock PDF Text"  # Ensure extracted text matches mock data

def test_extract_doc_name_and_version(doc_system):
    # Test extracting document names and versions from filenames.
    filename1 = "document_v1"
    filename2 = "report_v2"
    filename3 = "manual"

    assert doc_system.extract_doc_name_and_version(filename1) == ("document", "v1")
    assert doc_system.extract_doc_name_and_version(filename2) == ("report", "v2")
    assert doc_system.extract_doc_name_and_version(filename3) == ("manual", "v1")  # Default to v1 if no version is provided

def test_normalise_text(doc_system):
    # Test normalising text by removing spaces and standardising line endings.
    input_text = "Hello, World!   \nThis is a test.\tTabbed."
    expected_output = "Hello, World!\nThis is a test. Tabbed."
    assert doc_system.normalise_text(input_text) == expected_output

def test_compare_versions(doc_system):
    # Test comparing different document versions for changes.
    old_text = "Hello\nThis is version one."
    new_text = "Hello\nThis is version two."
    
    diff = doc_system.compare_versions(old_text, new_text)

    assert "- This is version one." in diff
    assert "+ This is version two." in diff

def test_process_versions(doc_system):
    # Test processing multiple versions of a document.
    doc_versions = {
        "doc1": [("v0", ""), ("v1", "Hello world."), ("v2", "Hello world!")]
    }
    processed_docs = doc_system.process_versions(doc_versions)

    assert len(processed_docs) == 2  # v0->v1 and v1->v2 should be processed
    assert "Version Change: v1 → v2" in processed_docs[-1].page_content  # Check if last version is processed

def test_get_chat_metrics_empty(doc_system):
    # Test getting chat metrics when there is no chat history.
    metrics = doc_system.get_chat_metrics()
    assert metrics == []

def test_get_chat_metrics_with_data(doc_system):
    # Test chat metrics with some chat history.
    doc_system.chat_history = [
        {"question": "What changed?", "answer": "The document was updated."}
    ]
    
    metrics = doc_system.get_chat_metrics()
    assert metrics[0][1] == "What changed?"  # Ensure the question is stored
    assert metrics[0][2] == 4  # Word count of the answer
