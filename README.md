Baltic Sea Ecosystem Risk Assessment Agent
A Docker-based web application for exploring Baltic Sea ecosystem conditions, risk patterns, environmental variables, and scientific literature using a local LLM and a Retrieval-Augmented Generation (RAG) pipeline.
Requirements
  - Git
  - Docker Desktop (Windows, macOS or Linux)
  - Ollama installed and running on the host computer
  - Internet connection (for downloading the models and building the Docker image)
  - Sufficient RAM and disk space for the LLM and embedding model

Models
Install the required models with Ollama:
  ollama pull gemma4:12b
  ollama pull nomic-embed-text
  
Make sure Ollama is running before starting the application.
Installation and startup
Clone the repository:
  git clone <REPOSITORY_URL>
  cd <REPOSITORY_DIRECTORY>
Build and start the application:
  docker compose up --build -d

The application is available at:
  http://localhost:5000
  or
  http://127.0.0.1:5000
  
Stop or restart
Stop the application:
  docker compose down
Start it again:
  docker compose up -d
View application logs:
  docker compose logs -f app
  
Data
Place the required CSV and scientific PDF files in the project's data/ directory. The application loads the datasets and indexes the scientific PDF documents when it starts.
Notes
- Ollama is expected to be running on the host computer and reachable by the Docker container through host.docker.internal.
- The current Docker Compose configuration uses gemma4:12b for text generation and nomic-embed-text for embeddings.
- The initial startup may take some time while the PDF corpus is indexed.
- The recommended browser is Opera.
