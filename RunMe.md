# This guide Provides step-by-step Instructions to Install and Run the Project

## This Section Explains How to Run the Project using the Docker Image

### Step 1: Either Use the Docker .tar File from this folder, or Pull the Image from Docker Hub. Use Either of the Following Commands:

Command to load Docker Image from .tar file: `docker load -i business-edge.tar`

Command to pull Docker Image from Docker Hub: `docker pull umar747/business-edge:latest`

### Step 2: Run the Docker Image as a Container Using the Following Command:

`docker run -d -p 7860:7860 -p 11434:11434 umar747/business-edge latest`

### Step 3: Wait for the Project to Finish Setting Up. You can View the Progress Using the Following Command:

`docker logs -f [Container ID]`

### Step 4: Navigate to Localhost Port 7860 in Your Browser Using the Following URL to Open the Gradio Interface:

`http://localhost:7860`



## This Section Explains How to Run the Project using the Raw Python Files

### Step 1: Install Ollama, Which is Required to Run Llama 3.1 8B Locally: 

For Linux install using the command below:

`curl -fsSL https://ollama.com/install.sh | sh`

For Windows: [Install Ollama for Windows](https://ollama.com/download/windows)
For MacOS: [Install Ollama for MacOS](https://ollama.com/download/mac)


### Step 2: After Installation, Start the Ollama Server Using the Command Below:

`ollama serve`

### Step 3: Download Llama 3.1 8B Model by Pulling the Llama 3.1 8B Model Using the Command Below:

`ollama pull llama3.1:8B`

### Step 4: Install Required Python Libraries by Running the Following Command to Install the Necessary Dependencies:

`pip install --no-cache-dir -r requirements.txt`

### Step 5: Once all Dependencies are Installed, Navigate to the Project Directory and Execute the app.py Python File and Click on the Link in the Terminal to Open the Gradio Interface:

`python app.py`
