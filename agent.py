import pandas as pd
import sqlite3
import glob
import os
import sqlite_utils # pip
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from contextlib import contextmanager
import re

@contextmanager
def get_connection():
    """Create and manage a database connection context."""
    conn = sqlite3.connect('telemetry.db')
    try:
        yield conn
    finally:
        conn.close()

def init_database():
    directory = 'docs/telemetry'
    """Process all Excel files in a specified directory."""
    # Find all Excel files in the directory
    # Delete existing database file if it exists
    if os.path.exists('telemetry.db'):
        os.remove('telemetry.db')
        print("Removed existing telemetry.db file")
    
    excel_files = glob.glob(os.path.join(directory, "*.xlsx"))
    
    if not excel_files:
        print(f"No Excel files found in '{directory}'")
        return
        
    print(f"Found {len(excel_files)} Excel files to process")
    
    for excel_path in excel_files:
        process_excel_file(excel_path)
    print("All files processed")

def clean_column_names(columns):
    """Clean column names by removing special characters and spaces."""
    return (columns
            .str.replace('\n', ' ', regex=True)
            .str.replace(r'Unnamed: \d+.*', '', regex=True)
            .str.strip()
            .str.replace(' ', '_')
            .str.replace('%', 'pct')
            .str.replace('>', 'gt')
            .str.replace('<', 'lt')
            .str.replace('#', 'num')
            .str.replace('[^a-zA-Z0-9_]', '_', regex=True)
            .str.replace('_{2,}', '_', regex=True))

def extract_date_suffix(metadata_df, file_name):
    """Extract date range suffix from metadata."""
    metadata_text = str(metadata_df.iloc[0, 0]) if not metadata_df.empty else ""
    date_match = re.search(r'Data Pulled: (.*?) - (.*?)(?:\t|$)', metadata_text)    
    
    if date_match:
        start_date = re.sub(r'[^0-9A-Za-z]', '_', date_match.group(1))
        end_date = re.sub(r'[^0-9A-Za-z]', '_', date_match.group(2))
        date_suffix = f"{start_date}_to_{end_date}"
    else:
        # Use filename without extension as fallback
        date_suffix = os.path.splitext(file_name)[0]
    return date_suffix

def save_to_database(df, sheet_name, date_suffix):
    """Save the processed data to a SQLite database."""
    # Create table name
    clean_sheet_name = sheet_name.replace('-', '_')
    table_name = f"{clean_sheet_name}_{date_suffix}"

    # Save to database
    with get_connection() as conn:
        df.to_sql(table_name, conn, if_exists='replace', index_label="row_index")
        
    print(f"  - Processed sheet: {table_name}")

def clean_dataframe(df):
     # Process column names
    df.columns = [' '.join(filter(None, col)).strip() for col in df.columns]
    df = df.replace('', pd.NA)
    
    # Clean column names
    df.columns = clean_column_names(df.columns)
    
    # Convert special columns if they exist
    if 'CPU_%Utilization_Core__Total_Time_gt_80%' in df.columns:
        try:
            df['CPU_%Utilization_Core__Total_Time_gt_80%'] = pd.to_timedelta(df['CPU_%Utilization_Core__Total_Time_gt_80%'])/60
        except:
            pass
    return df

def process_excel_file(excel_path):
    file_name = os.path.basename(excel_path)
    print(f"Processing: {file_name}")
    
    try:
        # Open the Excel file
        excel_file = pd.ExcelFile(excel_path)
        
        # Try to extract date range from metadata
        try:
            metadata_df = pd.read_excel(excel_file, sheet_name='WS-Data', header=None, skiprows=1, nrows=2)
            date_suffix = extract_date_suffix(metadata_df, file_name)
        except Exception:
            # Use filename without extension as fallback
            date_suffix = os.path.splitext(file_name)[0]
        
        # Process each sheet in the Excel file
        for sheet_name in excel_file.sheet_names:
            try:
                # Read sheet with multi-index header
                df = pd.read_excel(excel_file, sheet_name=sheet_name, header=[3, 4])
                
                df = clean_dataframe(df)
                
                save_to_database(df, sheet_name, date_suffix)
                
            except Exception as e:
                print(f"  - Error with sheet {sheet_name}: {str(e)}")
                
    except Exception as e:
        print(f"Error processing file {file_name}: {str(e)}")

@tool
def sql_query(query: str):
    """Execute a SQL SELECT query on a SQLite database and return results.

    Args:
        query (str): A valid SQL SELECT query to execute on the database

    Returns:
        list: A list of dictionaries containing query results, 
              where each dictionary represents a row"""  
    with sqlite3.connect('telemetry.db') as connection:
      return pd.read_sql_query(query, connection).to_dict(orient='records')

# Open the database
db = sqlite_utils.Database("telemetry.db")

# Extract schema as a dictionary
schema = {table: db[table].columns_dict for table in db.table_names()}
schema = "\n".join([f"Table: {table}\nColumns: {', '.join(columns.keys())}" for table, columns in schema.items()])



system_prompt = f"""
You are an expert SQL analyst. You must generate SQL queries **strictly based** on the provided database schema.
### Database Schema:
{schema}  
### Rules:
1. **Use only existing tables and columns.** Never invent names.
2. **Use the correct table based on the question**. The table names include date ranges, so choose the appropriate one.
3. **Refer to column names exactly as they appear and use double quotations(") for column names due to special charachters especially in functions like avg, max, etc** Example:
   - Instead of `cpu_utilization`, the correct column is `"CPU_%Utilization_All_CPU_Cores_Highest_avg_%"`. 
4. **If unsure, do NOT guess—ask for clarification.**  
Now, generate an appropriate SQL query.
"""


def sql_assistant(question):
    
    llm = ChatOllama(model='llama3.1:8b', temperature=0.1).bind_tools([sql_query])
    llm_without_tools = ChatOllama(model='llama3.1:8b', temperature=0.1)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=question)]
    print(messages)
    response =llm.invoke(messages)
    for tool_call in response.tool_calls:
        selected_tool = {"sql_query":sql_query}[tool_call["name"].lower()]
        tool_msg = selected_tool.invoke(tool_call)

        result_prompt = f"""
        Here are the results to answer the question{question}:
        {tool_msg}
        Please analyze these results and provide actionable insights.(DO NOT WRITE AN SQL QUERY)
        Format your response in a clear, concise manner without repeating all the raw data.
        """
        messages = [HumanMessage(content=result_prompt)]
        
    return llm_without_tools.invoke(messages).content






