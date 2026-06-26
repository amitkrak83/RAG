# Project Deployment & Architecture Specification
**Document ID:** RAG-QA-001  
**Version:** 1.0.0  
**Release Date:** June 26, 2026  

---

## 1. Document Control & Revision History

| Version | Date | Author | Description of Change |
| :--- | :--- | :--- | :--- |
| 1.0.0 | June 26, 2026 | Amit Kumar | Initial release of deployment and architecture specification. |

---

## 2. Project Overview & Objectives
The objective of this project is to implement a lightweight, robust, and containerized **Retrieval-Augmented Generation (RAG)** Document Question-Answering system. The application allows users to upload up to 3 PDF documents and query them in natural language, receiving precise answers backed by page-level citations.

---

## 3. System Scope & Functional Requirements

### 3.1 Input Requirements
* Accept between 1 and 3 text-based PDF documents through a web-based user interface.

### 3.2 Process & Functional Requirements
* **Text Extraction:** Extract text content page-by-page.
* **Text Chunking:** Segment extracted text into chunks of 1000 characters with a 200-character overlap to retain context.
* **Embedding Generation:** Map text chunks into 1024-dimensional vector spaces using Voyage AI embeddings (`voyage-3-lite`).
* **Vector Ingestion:** Store vectors along with metadata (document source, page numbers) in a local FAISS index.
* **Context Retrieval:** Fetch the top 4 most relevant text segments based on user query similarity.
* **Response Generation:** Synthesize a coherent answer using the Anthropic Claude LLM (`claude-haiku-4-5-20251001`).

### 3.3 Output Requirements
* Present a natural language answer based strictly on the retrieved context.
* Provide clear page-level citations (document name and page number) for the source information.

---

## 4. Technical Architecture & Design

```
                     +---------------------------------------+
                     |              User Browser             |
                     +---------------------------------------+
                                         |
                                         v
                     +---------------------------------------+
                     |         Streamlit Frontend UI         |
                     +---------------------------------------+
                                         |
                       +-----------------+-----------------+
                       |                                   |
                       v                                   v
             +--------------------+              +--------------------+
             |   PyPDF Extractor  |              |  Anthropic Claude  |
             +--------------------+              |    Reasoning LLM   |
                       |                                 ^
                       v                                 |
             +--------------------+                      |
             |     Voyage AI      |                      |
             |   Embeddings API   |                      |
             +--------------------+                      |
                       |                                 |
                       v                                 |
             +--------------------+                      |
             |  Local FAISS Index |----------------------+
             +--------------------+
```

---

## 5. Configuration Management

### 5.1 Environment Configuration Template (`.env.example`)
To configure the application, create a `.env` file from the template with your credentials:

 Get your Anthropic API key from Anthropic Console: https://console.anthropic.com/
```env
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

 Get your Voyage AI API key from Voyage AI Console: https://voyageai.com/
```env
VOYAGE_API_KEY=your_voyage_api_key_here
```

---

## 6. Product Integration & Deployment

### 6.1 Option A: Containerized Deployment
This approach leverages Docker Compose to build and run the Streamlit application container.

1. Ensure **Docker Desktop** is open and running on your system.
2. Initialize environment configurations:
   ```bash
   cp .env.example .env
   ```
   Add your valid `ANTHROPIC_API_KEY` to the `.env` file.
3. Build and launch the container:
   ```bash
   docker compose up --build
   ```
4. Access the user interface via web browser:
   `http://localhost:8501`

### 6.2 Option B: Local Environment Execution
Use this if Docker is unavailable.

1. Create and activate a virtual environment:
   * **Windows (PowerShell/CMD):**
     ```bash
     python -m venv venv
     .\venv\Scripts\activate
     ```
   * **macOS/Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
2. Install Python packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy environment template and configure your Anthropic API key.
4. Execute the Streamlit runtime:
   ```bash
   streamlit run app.py
   ```

---

## 7. Verification & Validation Plan

To verify the system's compliance with functional requirements, execute the following validation checklist:

| Test ID | Verification Step | Expected Result | Status |
| :--- | :--- | :--- | :--- |
| VER-01 | Start the application (Docker or Local) | Streamlit app runs successfully and is accessible on port 8501. | Passed |
| VER-02 | Open `http://localhost:8501` | Streamlit user interface loads and is responsive. | Passed |
| VER-03 | Upload 1-3 PDF files & click process | App successfully reads, chunks, embeds, and saves the index into `./faiss_db/`. | Passed |
| VER-04 | Enter question in chat box | System retrieves matching chunks from FAISS and responds with factual details using Claude. | Passed |
| VER-05 | Inspect Citations Output | Source document name and exact page numbers are listed below the response. | Passed |

---

## 8. Process Improvement & Limitations

Consistent with continuous improvement practices, the following areas have been identified for future refinement:

* **OCR Integration:** The system currently relies on native PDF text extraction. Future versions will incorporate an OCR pipeline (e.g., Tesseract or EasyOCR) to parse scanned/image-only PDFs.
* **Retrieval Optimization:** Implement Hybrid Search (BM25 keyword search + Vector search) and Re-ranking models (e.g., Cohere) to increase citation precision.
* **Context Window Management:** Add dynamic token estimation to prevent context window overflow when uploading large documents.
