# HP – Business Edge for LLM Deployment Planning

## Table of Contents
- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Use Cases](#use-cases)
- [Technology Stack](#technology-stack)
- [Installation & Setup](#installation--setup)
- [Usage Guide](#usage-guide)
- [Features](#features)
- [Testing & Accuracy Metrics](#testing--accuracy-metrics)
- [Acknowledgments](#acknowledgments)

---

## Project Overview
We are **Team 30**, and this project was developed as part of the **Systems Engineering module (COMP0016)** at UCL in collaboration with **HP Business Edge**. The objective is to build and containerize **Retrieval-Augmented Generation (RAG) pipelines** for three key use cases using **AI Studio**, deploying everything **locally** with the **Llama 3.1 8B model**.

### Key Milestones:
1. **Develop RAG Pipelines**: Implement three distinct use cases with full containerization and local deployment through **AI Studio**.
2. **Enable Business Leaders & Developers**: Provide an interactive **interface** that showcases **accuracy metrics** and allows users to assess AI-generated results.

---

## System Architecture
The system is built around **Retrieval-Augmented Generation (RAG)** principles and consists of the following components:

### **Core Components**
- **LLM (Llama 3.1 8B)**: Generates responses based on retrieved documents.
- **Vector Store (ChromaDB)**: Stores document embeddings for efficient retrieval.
- **User Interface (Gradio)**: Provides an interactive UI for document uploads and queries.
- **Backend Processing (Python, LangChain)**: Manages document retrieval, processing, and LLM interaction.
- **PDF Processing (pdfplumber, camelot-py)**: Extracts text and tables from PDF files.
- **Database (SQLite)**: Stores metadata and document processing information.
- **Containerization (AI Studio, Docker)**: Enables scalability and easy deployment.
- **Continuous Integration (GitHub Actions)**: Automates testing and deployment.

### **Workflow**
1. **Document Upload**: Users upload PDFs, which are processed using **pdfplumber** and **camelot-py**.
2. **Embedding Storage**: Extracted text is stored as embeddings in **ChromaDB**.
3. **Query Processing**: Queries are sent to the system, relevant documents are retrieved, and the LLM generates responses.
4. **Response Generation**: The output is displayed in the **Gradio interface**, and chat history is stored for reference.

---

## Use Cases
The project implements **three RAG-based applications**:

### 1. **RFQ Analysis**  
- Extracts insights from **Request for Quotations (RFQs)**.
- Answers user queries across multiple RFQs.
- Identifies trends to aid decision-making.

### 2. **Telemetry Data Interpretation**  
- Analyzes **telemetry Excel data**.
- Extracts insights on **CPU utilization, memory usage, and network performance**.

### 3. **Document Change Detection**  
- Identifies **differences between document versions**.
- Highlights key modifications for tracking changes.

---

## Technology Stack
| Component            | Technology Used         |
|----------------------|------------------------|
| **LLM**             | Llama 3.1 8B           |
| **Vector Store**    | ChromaDB              |
| **User Interface**  | Gradio                |
| **Backend**         | Python, LangChain     |
| **PDF Processing**  | pdfplumber, camelot-py |
| **Database**        | SQLite                |
| **Testing**         | Pytest                |
| **Containerization**| AI Studio, Docker     |


---

## Installation & Setup

### **Step 1: Install Ollama**
Ollama is required to run Llama 3.1 8B locally:
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### **Step 2: Start the Ollama Server**
```bash
ollama serve
```

### **Step 3: Download Llama 3.1 8B Model**
```bash
ollama pull llama3.1:8B
```

### **Step 4: Install Required Python Libraries**
```bash
pip install gradio langchain_ollama pdfplumber camelot-py sqlite_utils
```

### **Step 5: Run the Application**
```bash
python app.py
```
Click on the link in the terminal to open the Gradio interface.

---

## Usage Guide
- Open the **Gradio interface**.
- Select a **use case** (RFQ Analysis, Telemetry Data Interpretation, or Document Change Detection).
- Upload documents and submit queries.
- The backend retrieves relevant data and generates AI-powered responses.
- Results are displayed with chat history stored for reference.

---

## Features
✅ **Three Use Cases (RFQ Analysis, Telemetry, Change Detection)**  
✅ **User-Friendly Gradio Interface**  
✅ **Supports PDF Document Upload & Processing**  
✅ **Chat History Storage**  
✅ **Accuracy Metrics Displayed in UI**  
✅ **Full Containerization with AI Studio**  
✅ **Automated Testing with Pytest**  

---

## Testing & Accuracy Metrics
- **Automated Testing**: Pytest ensures system robustness.
- **Accuracy Metrics**: Performance insights are displayed in the UI.
- **Evaluation Tools**: ZbyHP GenAI Lab evaluates retrieval quality.

Run tests using:
```bash
pytest tests/
```

---

## Acknowledgments
- **HP Business Edge** for mentorship and guidance.
- **UCL COMP0016 Faculty** for their support.
- **Meta & Ollama** for providing Llama 3.1 8B.

---

For inquiries, contact:
- **[GitHub](https://github.com/omarknazir/Team30-UCL-HP)**  
- Email: ali.abbas.23@ucl.ac.uk, omar.nazir.23@ucl.ac.uk, umar.ali.23@ucl.ac.uk

