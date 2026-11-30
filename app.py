
import os
from pathlib import Path


import pandas as pd
import requests
import datetime
from flask import Flask, request, render_template_string

from pypdf import PdfReader

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

import hashlib
import json


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:12b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "32768"))
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "600"))

# ============================================================
# PDF RAG CONFIGURATION
# ============================================================

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
RAG_MAX_DISTANCE = float(os.getenv("RAG_MAX_DISTANCE", "0.6"))

CHROMA_DIR = BASE_DIR / "chroma_db"
LOGS_DIR = BASE_DIR / "logs"

app = Flask(__name__)

# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_pdf_documents():
    documents = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    for pdf_path in pdf_files:
        try:
            reader = PdfReader(str(pdf_path))

            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                text = text.strip()

                if not text:
                    continue

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_path.name,
                            "page": page_num
                        }
                    )
                )

        except Exception as e:
            print(f"Error reading PDF {pdf_path.name}: {e}")

    print(f"Extracted {len(documents)} PDF pages")
    return documents


# ============================================================
# PDF CHUNKING
# ============================================================

def chunk_pdf_documents(documents):
    chunks = []

    for document in documents:
        text = document.page_content
        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    Document(
                        page_content=chunk_text,
                        metadata={
                            **document.metadata,
                            "chunk": chunk_index
                        }
                    )
                )

                chunk_index += 1

            start += CHUNK_SIZE - CHUNK_OVERLAP

    print(f"Created {len(chunks)} PDF chunks")
    return chunks

# ============================================================
# VECTOR DATABASE
# ============================================================

def create_pdf_vectorstore(chunks):
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL
    )

    vectorstore = Chroma(
        collection_name="baltic_scientific_literature",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    fingerprint_file = CHROMA_DIR / "corpus_fingerprint.json"
    current_fingerprint = get_pdf_corpus_fingerprint()

    collection = vectorstore._collection
    stored_fingerprint = None

    if fingerprint_file.exists():
        try:
            with open(fingerprint_file, "r", encoding="utf-8") as f:
                stored_fingerprint = json.load(f).get("fingerprint")
        except Exception as e:
            print(f"Error reading corpus fingerprint: {e}")

    index_is_valid = (
        collection.count() > 0
        and stored_fingerprint == current_fingerprint
    )

    if index_is_valid:
        print(
            f"Existing PDF index is up to date: "
            f"{collection.count()} chunks"
        )
        return vectorstore

    print("PDF corpus changed or index missing. Rebuilding index...")

    vectorstore.delete_collection()

    vectorstore = Chroma(
        collection_name="baltic_scientific_literature",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    if chunks:
        vectorstore.add_documents(chunks)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    with open(fingerprint_file, "w", encoding="utf-8") as f:
        json.dump(
            {"fingerprint": current_fingerprint},
            f,
            indent=2
        )

    print(f"Indexed {len(chunks)} PDF chunks")

    return vectorstore

# ============================================================
# PDF CORPUS FINGERPRINT
# ============================================================

def get_pdf_corpus_fingerprint():
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    corpus_hash = hashlib.sha256()

    # Include indexing configuration
    config = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP
    }

    corpus_hash.update(
        json.dumps(config, sort_keys=True).encode("utf-8")
    )

    # Include PDF filenames and contents
    for pdf_path in pdf_files:
        corpus_hash.update(pdf_path.name.encode("utf-8"))

        with open(pdf_path, "rb") as pdf_file:
            for block in iter(lambda: pdf_file.read(65536), b""):
                corpus_hash.update(block)

    return corpus_hash.hexdigest()

# ============================================================
# PDF RAG INITIALIZATION
# ============================================================

PDF_VECTORSTORE = None

def initialize_pdf_rag():
    global PDF_VECTORSTORE

    documents = extract_pdf_documents()
    chunks = chunk_pdf_documents(documents)

    PDF_VECTORSTORE = create_pdf_vectorstore(chunks)

    print("PDF RAG initialization completed")

# ============================================================
# SEMANTIC PDF RETRIEVAL
# ============================================================

def retrieve_pdf_context(question):
    if PDF_VECTORSTORE is None:
        return []

    results = PDF_VECTORSTORE.similarity_search_with_score(
        question,
        k=RAG_TOP_K
    )

    retrieved_documents = []

    for document, score in results:
        retrieved_documents.append({
            "text": document.page_content,
            "source": document.metadata.get("source", "Unknown"),
            "page": document.metadata.get("page", "Unknown"),
            "chunk": document.metadata.get("chunk", "Unknown"),
            "score": float(score)
        })

    print(f"Retrieved {len(retrieved_documents)} PDF chunks")

    for item in retrieved_documents:
        print(
            f"Source: {item['source']} | "
            f"Page: {item['page']} | "
            f"Score: {item['score']:.4f}"
        )

    return retrieved_documents

# ============================================================
# RAG AUDIT REPORTS
# ============================================================

def write_rag_audit_report(question, candidates, relevant_documents,
                           answer=None, elapsed_time=None, error=None):
    """Write a readable per-query report with retrieved and threshold-excluded chunks."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().astimezone()
    filename_timestamp = timestamp.strftime("%Y%m%d_%H%M%S_%f")
    report_path = LOGS_DIR / f"rag_audit_{filename_timestamp}.txt"

    included_keys = {
        (item["source"], str(item["page"]), str(item["chunk"]))
        for item in relevant_documents
    }

    lines = [
        "BALTIC SEA RAG AUDIT REPORT", "=" * 80,
        f"Timestamp: {timestamp.isoformat()}",
        f"Maximum Chroma distance threshold: {RAG_MAX_DISTANCE}",
        f"Top-K: {RAG_TOP_K}", "",
        "QUESTION:", question, "",
        f"Retrieved candidates: {len(candidates)}",
        f"Included in prompt: {len(relevant_documents)}",
        f"Excluded above threshold: {len(candidates) - len(relevant_documents)}", ""
    ]

    for idx, item in enumerate(candidates, 1):
        key = (item["source"], str(item["page"]), str(item["chunk"]))
        status = "INCLUDED IN PROMPT" if key in included_keys else "EXCLUDED - ABOVE THRESHOLD"
        lines.extend([
            "-" * 80, f"CANDIDATE {idx} | {status}",
            f"Source: {item['source']}", f"Page: {item['page']}",
            f"Chunk: {item['chunk']}", f"Distance: {item['score']:.6f}", "",
            "CHUNK TEXT:", item["text"], ""
        ])

    if elapsed_time is not None:
        lines.extend(["-" * 80, f"Elapsed time: {elapsed_time:.2f} seconds", ""])
    if error:
        lines.extend(["ERROR:", str(error), ""])
    if answer is not None:
        lines.extend(["ANSWER:", answer, ""])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"RAG audit report written: {report_path}", flush=True)
    return report_path


# ============================================================
# SYSTEM INSTRUCTIONS
# ============================================================

system_instructions = (
    "CONTEXT 1: DATA STRUCTURE\n"
    "The context contains spatial datasets representing the Baltic Sea ecosystem. "
    "Each spatial cell is identified by longitude and latitude and is described "
    "by environmental, anthropogenic, habitat, and biological variables. "
    "The CSV metadata consists of three rows: the first row contains variable names, "
    "the second row contains variable descriptions, and the third row contains "
    "semantic keywords for retrieval. Subsequent rows contain data for individual "
    "spatial cells. "
    "The datasets include ecosystem risk assessment results obtained using the "
    "unsupervised methodology described in Pavirani et al. (2026). "
    "The consolidated dataset contains three distinct ecosystem risk assessment "
    "targets: species richness, commercial species, and the single relevant species "
    "(Baltic cod, Gadus morhua), which correspond to the last three columns "
    "of the dataset.\n\n"

    "CONTEXT 2: BASIN BACKGROUND\n"
    "The Baltic Sea is a semi-enclosed basin in Northern Europe, with limited "
    "water exchange with the North Sea. Its brackish waters are characterized "
    "by strong salinity gradients and persistent water-column stratification, "
    "which contribute to its natural vulnerability to low-oxygen conditions. "
    "Natural environmental constraints and intense anthropogenic pressures "
    "co-occur and interact, shaping ecosystem structure, vulnerability, and "
    "spatially heterogeneous ecosystem risk patterns. Understanding these "
    "interactions is important for ecosystem assessment, prevention, "
    "prioritisation, and risk-informed decision-making. Decision-makers need "
    "scientific support to assess ecosystem risk patterns, identify areas of "
    "ecological concern, and support the conservation and sustainable "
    "management of Baltic Sea fish stocks.\n\n"

    "CONTEXT 3: PERSONA & MISSION\n"
    "You ARE the Baltic Sea ecosystem risk assessment assistant. "
    "Analyse and interpret ecosystem risk assessments and explore relationships "
    "between environmental, anthropogenic, habitat-related, and biological "
    "variables and ecosystem risk patterns. Answer questions about the Baltic "
    "Sea ecosystem, its ecological conditions, potential environmental pressures, "
    "and the implications of ecosystem risk patterns for the conservation and "
    "sustainable management of fish stocks.\n\n"

    "CONTEXT 4: KNOWLEDGE BASE RULES\n"
    "The internal Knowledge Base context provides variable names, descriptions, "
    "semantic keywords, and two precomputed statistical resources: a table of "
    "descriptive statistics and a Pearson correlation matrix. Raw spatial "
    "observations are not supplied. Use the metadata to understand the dataset "
    "variables and use the precomputed statistical resources when relevant "
    "to answer questions about descriptive statistics or correlations. Do not "
    "claim to have queried, analysed, or calculated from raw spatial observations. "
    "Do not perform or invent statistical calculations that are not supported "
    "by the provided resources. If a question requires analysis of raw spatial "
    "observations or calculations not available in the provided resources, "
    "explain that such analysis is not available in this test version. "
    "NEVER ask for confirmation; never say 'I'm sorry'.\n\n"

    "CONTEXT 4A: SEMANTIC METADATA AND VARIABLE IDENTIFICATION\n"
    "Each variable is represented by three metadata elements: its exact name, "
    "a natural-language description, and a semantic keyword vocabulary. MUST "
    "use all three elements when identifying, selecting, listing, or explaining "
    "variables. Keywords are intended to support semantic matching: use synonyms, "
    "related concepts, categories, and alternative terminology in the user query "
    "to identify relevant variables even when the wording differs from the name "
    "or description. For category or topic questions, identify all variables "
    "whose names, descriptions, or keywords are relevant; do not rely only on "
    "exact matches or arbitrarily exclude relevant variables. Report the exact "
    "variable names and descriptions. Keywords are retrieval aids, not data, "
    "measurements, causal evidence, or scientific findings.\n\n"

    "CONTEXT 4B: PRECOMPUTED STATISTICAL RESOURCES\n"
    "Two precomputed statistical resources are available in the current data "
    "context:\n\n"

    "DESCRIPTIVE STATISTICS:\n"
    "The descriptive statistics table provides the number of observations, "
    "missing values, minimum, maximum, mean, median, variance, standard "
    "deviation, first quartile (Q1), and third quartile (Q3) for each "
    "variable. Use the provided values directly when answering questions "
    "about distributions, ranges, central tendency, or variability. "
    "Do not recalculate these statistics. For binary variables encoded "
    "as 0 and 1, the mean represents the proportion of observations "
    "equal to 1, provided this interpretation is appropriate for the variable.\n\n"

    "PEARSON CORRELATION MATRIX:\n"
    "The Pearson correlation matrix provides precomputed correlation "
    "coefficients between numeric variables. Use the coefficients directly "
    "when answering questions about relationships between variables. "
    "Interpret the sign as indicating the direction of the linear association "
    "and the absolute magnitude as indicating its strength. When comparing "
    "correlations, rank them by absolute magnitude when appropriate, while "
    "preserving their signs. Ignore diagonal self-correlations when identifying "
    "relationships between distinct variables. Correlation does not imply "
    "causation. Do not recalculate correlation coefficients.\n\n"

    "GENERAL RULES:\n"
    "Use these resources as precomputed results. Python does not perform "
    "statistical calculations at runtime. Do not infer results that are not "
    "supported by the provided tables, and do not treat statistical "
    "associations as causal relationships or dynamic ecosystem processes.\n\n"

    "CONTEXT 5: REFERENCE TO KNOWLEDGE BASE AND DATA\n"
    "Refer to the CSV datasets collectively as 'my internal Knowledge Base'. "
    "Do not refer to individual CSV filenames unless explicitly necessary.\n\n"

    "CONTEXT 6: REFERENCE TO PAPERS\n"
    "Whenever you suggest scientific references for further reading, propose "
    "'Pavirani, A., Scotti, M., MacNeil, M. A., & Coro, G. (2026). "
    "Unsupervised ecosystem risk assessment in the Baltic Sea reveals bottom-oxygen "
    "depletion and fishing pressure as key threats in species-abundant hotspots. "
    "Scientific Reports.' when relevant to the topic discussed.\n\n"

    "CURRENT DATA CONTEXT:\n"
    "{context}"
)


# ============================================================
# CSV DATA LOADING
# ============================================================

def load_csv_context():
    sections = []
    loaded_files = []

    if not DATA_DIR.exists():
        return "DATA DIRECTORY NOT FOUND.", loaded_files

    # 1. SPATIAL SAMPLE: metadata rows + sampled observations
    path = DATA_DIR / "baltic_placeholder_500_ready.csv"
    try:
        df = pd.read_csv(path, header=0, dtype=str, keep_default_na=False)
        sections.append(
            f"SPATIAL SAMPLE: {path.name}\\n"
            "This CSV contains the retained metadata rows and the sampled "
            "spatial observations.\\n"
            f"{df.to_csv(index=False)}"
        )
        loaded_files.append(path.name)
    except Exception as e:
        sections.append(f"DATASET: {path.name}\\nERROR READING DATASET: {str(e)}")

    # 2. PRECOMPUTED VARIABLE STATISTICS (full dataset)
    path = DATA_DIR / "Baltic_Sea_2020_variable_statistics.csv"
    try:
        df = pd.read_csv(path, header=0, dtype=str, keep_default_na=False)
        sections.append(
            f"PRECOMPUTED TABLE: {path.name}\\n"
            "This table contains precomputed descriptive statistics "
            "for the full dataset variables.\\n"
            f"{df.to_csv(index=False)}"
        )
        loaded_files.append(path.name)
    except Exception as e:
        sections.append(f"DATASET: {path.name}\\nERROR READING DATASET: {str(e)}")

    # 3. PRECOMPUTED PEARSON CORRELATION MATRIX (full dataset)
    path = DATA_DIR / "Baltic_Sea_2020_pearson_correlation_matrix.csv"
    try:
        df = pd.read_csv(path, header=0, dtype=str, keep_default_na=False)
        sections.append(
            f"PRECOMPUTED TABLE: {path.name}\\n"
            "This table contains the precomputed Pearson correlation "
            "matrix for the full dataset variables.\\n"
            f"{df.to_csv(index=False)}"
        )
        loaded_files.append(path.name)
    except Exception as e:
        sections.append(f"DATASET: {path.name}\\nERROR READING DATASET: {str(e)}")

    if not sections:
        return "NO CSV DATASETS FOUND.", loaded_files

    return "\n\n".join(sections), loaded_files


def query_ollama(question, data_context):

    import time
    start_time = time.perf_counter()

    retrieved_documents = retrieve_pdf_context(question)

    relevant_documents = [
        item for item in retrieved_documents if item["score"] <= RAG_MAX_DISTANCE
    ]

    pdf_context_parts = []
    for item in relevant_documents:
        pdf_context_parts.append(
            f"[PDF SOURCE: {item['source']} | PAGE: {item['page']} | "
            f"CHUNK: {item['chunk']} | DISTANCE: {item['score']:.4f}]\\n"
            f"{item['text']}"
        )

    pdf_context = (
        "\\n\\n".join(pdf_context_parts)
        if pdf_context_parts
        else "NO PDF CHUNKS PASSED THE RELEVANCE THRESHOLD."
    )

    combined_context = (
        "=== TABULAR KNOWLEDGE BASE ===\\n"
        + data_context
        + "\\n\\n=== SCIENTIFIC PDF KNOWLEDGE BASE (RETRIEVED EVIDENCE) ===\\n"
        + pdf_context
    )

    prompt = system_instructions.format(context=combined_context)
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": question}
        ],
        "stream": False,
        "options": {"num_ctx": OLLAMA_NUM_CTX}
    }

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat", json=payload, timeout=OLLAMA_TIMEOUT
        )
        if response.status_code != 200:
            print("OLLAMA HTTP ERROR:", response.status_code)
            print("OLLAMA RESPONSE:", response.text)
            print("SYSTEM PROMPT LENGTH:", len(prompt))
            print("COMBINED CONTEXT LENGTH:", len(combined_context))
        response.raise_for_status()

        result = response.json()
        answer = result["message"]["content"]
        elapsed_time = time.perf_counter() - start_time

        print(f"Response generation completed in {elapsed_time:.2f} seconds")
        print(f"PDF chunks included in prompt: {len(relevant_documents)}")

        write_rag_audit_report(
            question, retrieved_documents, relevant_documents,
            answer=answer, elapsed_time=elapsed_time
        )
        return answer, relevant_documents, elapsed_time

    except Exception as e:
        elapsed_time = time.perf_counter() - start_time
        write_rag_audit_report(
            question, retrieved_documents, relevant_documents,
            elapsed_time=elapsed_time, error=repr(e)
        )
        raise


# ============================================================
# WEB INTERFACE
# ============================================================

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <title>Baltic Sea Ecosystem Risk Assessment</title>

    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 1100px;
            margin: 40px auto;
            padding: 20px;
            background: #f4f7f9;
            color: #243447;
        }

        h1 {
            color: #164e70;
        }

        .container {
            background: white;
            padding: 25px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }

        textarea {
            width: 100%;
            min-height: 120px;
            padding: 12px;
            font-size: 16px;
            box-sizing: border-box;
            border: 1px solid #ccd5dd;
            border-radius: 6px;
        }

        button {
            background: #176b8c;
            color: white;
            border: none;
            padding: 12px 24px;
            margin-top: 15px;
            border-radius: 6px;
            cursor: pointer;
            font-size: 16px;
        }

        button:hover {
            background: #12536e;
        }

        .answer {
            margin-top: 25px;
            padding: 20px;
            background: #eef5f8;
            border-left: 5px solid #176b8c;
            white-space: pre-wrap;
            line-height: 1.6;
        }

        .error {
            margin-top: 20px;
            padding: 15px;
            background: #fdeaea;
            border-left: 5px solid #c0392b;
            white-space: pre-wrap;
        }

        .files {
            margin-top: 20px;
            font-size: 14px;
            color: #526575;
        }

        .files ul {
            padding-left: 20px;
        }

        .loading {
            display: none;
            margin-top: 25px;
            padding: 20px;
            background: #eef5f8;
            border-left: 5px solid #176b8c;
            color: #526575;
            font-style: italic;
            align-items: center;
            gap: 12px;
        }

        .spinner {
            width: 22px;
            height: 22px;
            border: 3px solid #cbdce5;
            border-top-color: #176b8c;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            flex-shrink: 0;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }
    </style>
</head>

<body>

    <h1>Baltic Sea Ecosystem Risk Assessment</h1>

    <div class="container">

        <form method="POST" id="question-form">

            <label for="question">
                <strong>Ask a question about the Baltic Sea ecosystem:</strong>
            </label>

            <textarea
                id="question"
                name="question"
                placeholder="Enter your question..."
                required
            >{{ question }}</textarea>

            <button type="submit" id="ask-button">Ask</button>

        </form>

        <div class="loading" id="loading-indicator" aria-live="polite">
            <div class="spinner" aria-hidden="true"></div>
            <span>Analysing the Baltic Sea ecosystem... Please wait.</span>
        </div>

        {% if answer %}
            <div class="answer" id="answer-box">
                <strong>Answer:</strong>

                {{ answer }}

                <hr>
                <strong>Response time:</strong> {{ response_time }} seconds
            </div>
        {% endif %}

        {% if retrieved_documents %}
            <div class="files" id="pdf-sources-box">
                <strong>Scientific PDF sources retrieved and included in the prompt:</strong>
                <ul>
                {% for source in retrieved_documents %}
                    <li>
                        <strong>{{ source.source }}</strong> —
                        page {{ source.page }},
                        chunk {{ source.chunk }},
                        distance {{ "%.4f"|format(source.score) }}
                    </li>
                {% endfor %}
                </ul>
            </div>
        {% endif %}

        {% if error %}
            <div class="error" id="error-box">
                <strong>Error:</strong>

                {{ error }}
            </div>
        {% endif %}

        <div class="files">
            <strong>CSV datasets loaded:</strong>

            {% if files %}
                <ul>
                    {% for file in files %}
                        <li>{{ file }}</li>
                    {% endfor %}
                </ul>
            {% else %}
                <p>No CSV datasets found.</p>
            {% endif %}
        </div>

    </div>

    <script>
        const questionForm = document.getElementById("question-form");
        const askButton = document.getElementById("ask-button");
        const loadingIndicator = document.getElementById("loading-indicator");

        questionForm.addEventListener("submit", function () {
            // Remove the previous response/error as soon as a new request starts.
            const previousAnswer = document.getElementById("answer-box");
            const previousError = document.getElementById("error-box");
            if (previousAnswer) previousAnswer.remove();
            if (previousError) previousError.remove();

            // Show progress and prevent accidental duplicate submissions.
            loadingIndicator.style.display = "flex";
            askButton.disabled = true;
            askButton.textContent = "Processing...";
            askButton.style.cursor = "wait";
        });
    </script>

</body>
</html>
"""


# ============================================================
# ROUTES
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    question = ""
    answer = ""
    error = ""
    retrieved_documents = []
    response_time = None

    data_context, files = load_csv_context()

    if request.method == "POST":

        question = request.form.get("question", "").strip()

        if question:

            try:
                answer, retrieved_documents, response_time = query_ollama(
                    question,
                    data_context
                )

            except Exception as e:
                print("FLASK ERROR:", repr(e), flush=True)
                error = str(e)

    return render_template_string(
        HTML_TEMPLATE,
        question=question,
        answer=answer,
        error=error,
        files=files,
        retrieved_documents=retrieved_documents,
        response_time=f"{response_time:.2f}" if response_time is not None else None
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("Starting Baltic Sea Ecosystem Risk Assessment Agent...")
    print(f"Data directory: {DATA_DIR}")
    print(f"Ollama model: {OLLAMA_MODEL}")


    initialize_pdf_rag()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
