# Use Ubuntu as the base image
FROM ubuntu:22.04

# Set non-interactive mode for automated installations
ENV DEBIAN_FRONTEND=noninteractive

# Install required dependencies
RUN apt-get update && apt-get install -y \
    curl wget unzip tar sudo python3 python3-pip \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*  # Clean up apt cache to reduce image size

# Install Ollama manually (more reliable)
RUN curl -fsSL https://ollama.com/install.sh -o ollama.sh \
    && chmod +x ollama.sh \
    && ./ollama.sh \
    && rm ollama.sh  # Remove installer after installation

# Set Ollama binary path
ENV PATH="/root/.ollama/bin:$PATH"

# Verify Ollama installation
RUN ollama --version

# Install Python dependencies
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app files into the container
COPY . .

# Create an entrypoint script
RUN echo '#!/bin/bash\n\
# Start Ollama service in the background\n\
ollama serve &\n\
# Wait for Ollama to be ready\n\
until ollama list; do\n\
  echo "Waiting for Ollama..."\n\
  sleep 2\n\
done\n\
# Pull the Llama model if not already available\n\
ollama pull llama3.1:8b\n\
# Start your application\n\
exec python3 app.py\n\
' > /app/entrypoint.sh && chmod +x /app/entrypoint.sh

# Expose necessary ports
EXPOSE 7860 11434

# Set the entrypoint
ENTRYPOINT ["/app/entrypoint.sh"]
