import os
import shutil
import gradio as gr
from rfq_rag import RFQRAG
from documentation import Documentation
from agent import sql_assistant, init_database

# Define the folders to store uploaded files
UPLOAD_FOLDER_RFQ = "docs/rfqs"
UPLOAD_FOLDER_DOC = "docs/documentation"
UPLOAD_FOLDER_TEL = "docs/telemetry"

# Define a theme for the interface
theme = gr.themes.Ocean(
    primary_hue="purple",
    secondary_hue="blue",
    neutral_hue="neutral",
    font=[gr.themes.GoogleFont('Inter'), 'Roboto', 'system-ui', 'sans-serif']
).set(
    button_large_radius='*radius_sm',
    button_small_radius='*radius_sm',
    button_medium_radius='*radius_sm'
)

gr.Blocks.theme = theme

# Initialize the RAG system
rfq_rag = RFQRAG()
documentation = Documentation()
telemetry_metrics = []

def get_telemetry_response(message, history):
    # Handle chat messages and return Telemetry responses
    init_database()
    response = sql_assistant(message)
    telemetry_metrics.append({"question": message, "answer": response})
    return response
    
def get_document_response(message, history):
    # Handle chat messages and return Documentation responses

    response = documentation.get_answer(message)
    return response

def get_rfq_response(message, history):
    # Handle chat messages and return RFQ responses

    response = rfq_rag.get_ans(message)
    return response

def get_metrics():
    # Get all chat metrics for the metrics tab

    full_telemetry_metrics = []

    # Calculate metrics for telemetry use case
    if telemetry_metrics:
        for idx, interaction in enumerate(telemetry_metrics, 1):
            full_telemetry_metrics.append([
                idx,
                # Truncate long questions for readability
                interaction["question"][:50] + "..." if len(interaction["question"]) > 50 else interaction["question"],
                len(interaction["answer"].split()),  # Word count of answer
                len(interaction["answer"])  # Character count of answer
            ])

    # Collect metrics for all use cases
    all_metrics = (documentation.get_chat_metrics() or []) + (rfq_rag.get_chat_metrics() or []) + (full_telemetry_metrics or [])

    return all_metrics

def upload_files(files, folder_name):
    # Handle file uploads and move them to the documentation folder
    
    if not os.path.exists(folder_name):
        os.makedirs(folder_name)  # Ensure the folder exists

    for file in files:
        destination_path = os.path.join(folder_name, os.path.basename(file))  # Get filename
        shutil.move(file, destination_path)  # Move file to the target folder
    
    if folder_name == UPLOAD_FOLDER_DOC:
        documentation.setup_rag_system()  # Reload documents after upload

    return f"Uploaded {len(files)} files successfully!"

def delete_uploaded_files(folder_name):
    # Delete all files in the upload folder and reset documentation setup status
    
    protected_files = ["RFQ1.pdf","RFQ2.pdf", "RFQ3.pdf", "SampleTelemetryData.xlsx"]
    
    if not os.path.exists(folder_name):
        return "The upload folder is already empty."

    # If the folder matches the protected folder, preserve certain files
    for file in os.listdir(folder_name):
        file_path = os.path.join(folder_name, file)
        if os.path.isfile(file_path) and file not in protected_files:
            os.remove(file_path)  # Delete only non-protected files
    
    if folder_name == UPLOAD_FOLDER_DOC:
        documentation.reset()
    
    return "All uploaded files have been deleted successfully! Please upload files before asking any questions."

# Run this on app startup to clear the upload folders
delete_uploaded_files(UPLOAD_FOLDER_DOC)
delete_uploaded_files(UPLOAD_FOLDER_RFQ)
delete_uploaded_files(UPLOAD_FOLDER_TEL)

# Documentation Chat Tab
with gr.Blocks() as document:
   
    gr.Markdown("### Documentation Chat")
    document_chat = gr.ChatInterface(
        fn=get_document_response,
        type="messages",
        examples=["What changes were made between v1 and v2?", "What changes were made between v2 and v3?"],
        description="Ask questions about changes in documentation",
        save_history=True,
        editable=True
    )

    # Area to upload new files
    gr.Markdown("### Upload New Documentation")
    upload_button = gr.Files(file_types=[".pdf"], type="filepath", label="Upload PDFs")
    upload_output = gr.Textbox(label="Upload Status")
    upload_button.upload(fn=upload_files,inputs=[upload_button, gr.State(UPLOAD_FOLDER_DOC)], outputs=upload_output)

    # Button to delete uploaded files
    delete_button = gr.Button("Clear Upload Folder", variant="stop")
    delete_output = gr.Textbox(label="Delete Status")
    delete_button.click(fn=delete_uploaded_files, inputs=gr.State(UPLOAD_FOLDER_DOC), outputs=delete_output)

# Telemetry Chat Tab
with gr.Blocks() as telemetry:
    gr.Markdown("### Telemetry Chat")
    document_chat = gr.ChatInterface(
        fn=get_telemetry_response,
        type="messages",
        examples=["How many workstations are used?", 
             "What is the average CPU uptime?"],
        description="Ask questions about telemetry data.",
        save_history=True,
        editable=True
    )
    
    # Area to upload new files
    gr.Markdown("### Upload New Excel File")
    upload_button = gr.Files(file_types=[".xlsx"], type="filepath", label="Upload Spreadsheets")
    upload_output = gr.Textbox(label="Upload Status")
    upload_button.upload(fn=upload_files, inputs=[upload_button, gr.State(UPLOAD_FOLDER_TEL)], outputs=upload_output)

    # Button to delete uploaded files
    delete_button = gr.Button("Clear Upload Folder", variant="stop")
    delete_output = gr.Textbox(label="Delete Status")
    delete_button.click(fn=delete_uploaded_files, inputs=gr.State(UPLOAD_FOLDER_TEL), outputs=delete_output)

# Documentation RFQ Tab
with gr.Blocks() as rfq:
    gr.Markdown("### RFQ Chat")
    document_chat = gr.ChatInterface(
        fn=get_rfq_response,
        type="messages",
        examples=["Give me the trends of Tier 1 from all the RFQs?", 
             "Provide insights on NAS SSD across all the RFQs?"],
        description="Ask questions about RFQ data.",
        save_history=True,
        editable=True
    )
    
    # Area to upload new files
    gr.Markdown("### Upload New RFQ File")
    upload_button = gr.Files(file_types=[".pdf"], type="filepath", label="Upload RFQ pdfs")
    upload_output = gr.Textbox(label="Upload Status")
    upload_button.upload(fn=upload_files, inputs=[upload_button, gr.State(UPLOAD_FOLDER_RFQ)], outputs=upload_output)

    # Button to delete uploaded files
    delete_button = gr.Button("Clear Upload Folder", variant="stop")
    delete_output = gr.Textbox(label="Delete Status")
    delete_button.click(fn=delete_uploaded_files, inputs=gr.State(UPLOAD_FOLDER_RFQ), outputs=delete_output)

# Chat Metrics Tab
metrics = gr.Interface(
    fn=get_metrics,
    inputs=None,
    outputs=gr.Dataframe(headers=["Interaction #", "Question", "Answer Word Count", "Answer Character Count"]),
    title="Chat Metrics",
)

# Create tabbed interface
app = gr.TabbedInterface(
    [telemetry, document, rfq, metrics],
    ["Telemetry" ,"Documentation","RFQ", "Metrics"],
    title="HP - Business Edge", 
    theme = theme,
    css="body { color-scheme: dark; }"
)

app.launch(share=True, server_name="0.0.0.0", server_port=7860)