import sqlite3
import pandas as pd
import pytest
import sys
from unittest.mock import patch, MagicMock
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from agent import init_database, process_excel_file, clean_column_names, extract_date_suffix, clean_dataframe, save_to_database, sql_query


@pytest.fixture
def setup_test_environment(tmp_path):
  """Set up a temporary test environment."""
  # Create a temporary directory for test Excel files
  test_dir = tmp_path / "docs" / "telemetry"
  test_dir.mkdir(parents=True)

  # Create a sample Excel file
  excel_path = test_dir / "test_file.xlsx"
  with pd.ExcelWriter(excel_path) as writer:
    # Write a sample sheet with metadata and data
    metadata = pd.DataFrame([["Data Pulled: Dec 09 2024 00:00:01 - Dec 13 2024 23:59:59"]])
    metadata.to_excel(writer, sheet_name="WS-Data", index=False, header=False)
    data = pd.DataFrame({
      ("Header1", "Subheader1"): [1, 2],
      ("Header2", "Subheader2"): [3, 4]
    })
    data.to_excel(writer, sheet_name="Sheet1", index=True, header=True, startrow=3)

  return str(tmp_path)

def test_init_database(setup_test_environment):
    """Test the init_database function."""
    test_db_path = os.path.join(setup_test_environment, "test.db")
    
    # Create patches to redirect all database operations
    with patch("agent.glob.glob") as mock_glob, \
         patch("agent.process_excel_file") as mock_process, \
         patch("agent.sqlite3.connect") as mock_connect, \
         patch("agent.os.path.exists") as mock_exists, \
         patch("agent.os.remove") as mock_remove:
        
        # Setup mocks
        mock_glob.return_value = [os.path.join(setup_test_environment, "docs", "telemetry", "test_file.xlsx")]
        mock_exists.return_value = True  # Pretend the DB file exists
        
        # Run the function
        init_database()
        
        # Verify behavior
        mock_remove.assert_called_once()  # Verify it tried to remove the DB
        mock_process.assert_called_once_with(mock_glob.return_value[0])

def test_clean_column_names():
  """Test the clean_column_names function."""
  columns = pd.Index(["Column 1", "Unnamed: 2", "Special%Column#"])
  cleaned_columns = clean_column_names(columns)
  expected = ["Column_1", "", "SpecialpctColumnnum"]
  assert list(cleaned_columns) == expected

def test_extract_date_suffix():
  """Test the extract_date_suffix function."""
  metadata_df = pd.DataFrame([["Data Pulled: Dec 09 2024 00:00:01 - Dec 13 2024 23:59:59"]])
  file_name = "test_file.xlsx"
  date_suffix = extract_date_suffix(metadata_df, file_name)
  assert date_suffix == "Dec_09_2024_00_00_01_to_Dec_13_2024_23_59_59"

def test_clean_dataframe():
  """Test the clean_dataframe function."""
  df = pd.DataFrame({
    ("Header1", "Subheader1"): [1, 2],
    ("Header2", "Subheader2"): [3, 4]
  })
  df.columns = pd.MultiIndex.from_tuples(df.columns)
  cleaned_df = clean_dataframe(df)
  assert "Header1_Subheader1" in cleaned_df.columns
  assert "Header2_Subheader2" in cleaned_df.columns

def test_save_to_database(setup_test_environment):
  """Test the save_to_database function."""
  df = pd.DataFrame({"Column1": [1, 2], "Column2": [3, 4]})
  sheet_name = "Sheet1"
  date_suffix = "Dec_09_2024_00_00_01_to_Dec_13_2024_23_59_59"
  save_to_database(df, sheet_name, date_suffix)

  # Verify the table exists in the database
  with sqlite3.connect("telemetry.db") as conn:
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
  assert (f"{sheet_name}_{date_suffix}",) in tables

def test_process_excel_file(setup_test_environment):
  """Test the process_excel_file function."""
  excel_path = os.path.join(setup_test_environment, "docs", "telemetry", "test_file.xlsx")
  process_excel_file(excel_path)

  # Verify the table exists in the database
  with sqlite3.connect("telemetry.db") as conn:
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
  assert any("Sheet1" in table[0] for table in tables)
  