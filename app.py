import os
import streamlit as st
from dotenv import load_dotenv
import logging

# Configure logging to output detailed RAG pipeline logs to console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("rag_pipeline")

# Import PDF processing tools
from pypdf import PdfReader

# Import LangChain tools for RAG pipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
import shutil
from pydantic import BaseModel, Field
from typing import List

# Load environment variables (from .env file)
load_dotenv()

class AnswerWithCitations(BaseModel):
    answer: str = Field(description="The factual answer to the question based on the provided context. If context doesn't contain the answer, say 'I cannot find the answer in the uploaded documents.'")
    citations: List[str] = Field(default=[], description="List of sources and pages actually used to construct the answer, e.g. ['Doc.pdf (Page 2)']. Leave empty if answer not found.")

# Streamlit App Configurations
st.set_page_config(page_title="Document Q&A Bot", layout="wide")

@st.cache_resource
def get_embedding_model(voyage_api_key: str):
    """
    Loads and caches the Voyage AI embedding model to avoid redundant
    loading overhead across startup checks, document indexing, and user querying.
    """
    logger.info("Initializing Voyage AI Embeddings (model: voyage-3-lite)...")
    return VoyageAIEmbeddings(model="voyage-3-lite", voyage_api_key=voyage_api_key)

# --- INITIALIZATION ---
# Get API Keys from environment
anthropic_key = os.getenv("ANTHROPIC_API_KEY")
voyage_key = os.getenv("VOYAGE_API_KEY")
faiss_db_path = "./faiss_db"

def get_indexed_documents(voyage_api_key: str):
    """
    Checks if the local FAISS index exists and retrieves
    the unique filenames of documents already indexed.
    """
    if not os.path.exists(os.path.join(faiss_db_path, "index.faiss")) or not voyage_api_key:
        return []
    try:
        logger.info("Local FAISS index found. Loading metadata...")
        embeddings = get_embedding_model(voyage_api_key)
        # Load local FAISS database (allowing dangerous deserialization since it's local)
        db = FAISS.load_local(faiss_db_path, embeddings, allow_dangerous_deserialization=True)
        sources = set()
        for doc in db.docstore._dict.values():
            source = doc.metadata.get("source")
            if source:
                sources.add(source)
        logger.info("Successfully loaded metadata for documents: %s", list(sources))
        return list(sources)
    except Exception as e:
        logger.error("Error reading FAISS metadata: %s", str(e))
    return []

# Check for existing documents in FAISS DB on startup or key entry
existing_docs = []
if voyage_key:
    existing_docs = get_indexed_documents(voyage_key)
    if existing_docs and "db_ready" not in st.session_state:
        st.session_state["db_ready"] = True

st.title("Document Q&A Assistant (RAG)")
st.write("Upload PDF documents, ask questions, and get answers with clear citations!")

# Sidebar configuration
with st.sidebar:
    st.header("Setup & Upload")
    
    # Check for Anthropic API key (for Q&A)
    if not anthropic_key:
        anthropic_key = st.text_input("Enter Anthropic API Key:", type="password", key="anthropic_input")
        if anthropic_key:
            os.environ["ANTHROPIC_API_KEY"] = anthropic_key
            st.rerun()
            
    # Check for Voyage AI API key (for embeddings)
    if not voyage_key:
        voyage_key = st.text_input("Enter Voyage AI API Key:", type="password", key="voyage_input")
        if voyage_key:
            os.environ["VOYAGE_API_KEY"] = voyage_key
            st.rerun()
            
    st.markdown("---")
    
    # Show currently indexed documents if any exist
    if existing_docs:
        st.markdown("**Currently Indexed Documents:**")
        for doc in existing_docs:
            st.markdown(f"- {doc}")
        
        # Reset button to clear database
        if st.button("Clear DB & Reset"):
            try:
                logger.info("Clearing local FAISS database...")
                if os.path.exists(faiss_db_path):
                    shutil.rmtree(faiss_db_path)
                st.session_state["db_ready"] = False
                st.rerun()
            except Exception as e:
                st.error(f"Error resetting database: {str(e)}")
        st.markdown("---")


    # File Uploader for 1 to 3 PDFs
    uploaded_files = st.file_uploader(
        "Upload PDF documents (Max 3)", 
        type="pdf", 
        accept_multiple_files=True
    )
    
    # Limit to maximum 3 files as required
    if uploaded_files and len(uploaded_files) > 3:
        st.warning("Please upload up to 3 documents only.")
        uploaded_files = uploaded_files[:3]

    process_button = st.button("Process & Index Documents", disabled=not uploaded_files)

# --- HELPER FUNCTIONS ---

def extract_chunks_from_pdfs(files):
    """
    Extracts text page-by-page from uploaded PDFs and creates chunks
    with source and page metadata for accurate citation.
    """
    logger.info("Starting text extraction from %d uploaded PDF file(s)", len(files))
    all_chunks = []
    
    # Use standard text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    
    for file in files:
        # Reset file pointer to the beginning of the stream
        file.seek(0)
        # Read the PDF using PyPDF
        pdf_reader = PdfReader(file)
        logger.info("Processing file: %s (Total pages: %d)", file.name, len(pdf_reader.pages))
        
        for page_num, page in enumerate(pdf_reader.pages, start=1):
            text = page.extract_text()
            if not text or not text.strip():
                logger.warning("Empty or unreadable text on page %d of %s", page_num, file.name)
                continue
                
            # Create a document chunk for the page content
            chunks = text_splitter.split_text(text)
            logger.info("Page %d: Extracted %d characters, split into %d chunks", page_num, len(text), len(chunks))
            
            for chunk in chunks:
                # Store metadata so we can trace back references later
                all_chunks.append({
                    "text": chunk,
                    "metadata": {
                        "source": file.name,
                        "page": page_num
                    }
                })
                
    logger.info("Text extraction finished. Generated %d chunks in total", len(all_chunks))
    return all_chunks

def index_documents_to_faiss(chunks, voyage_api_key):
    """
    Generates embeddings using Voyage AI and stores chunks in a local FAISS database.
    """
    logger.info("Initializing Voyage AI Embeddings...")
    embeddings = get_embedding_model(voyage_api_key)
    
    # Extract texts and metadata
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    
    logger.info("Creating local FAISS database with cosine similarity (MAX_INNER_PRODUCT)...")
    # Build FAISS index from texts using Cosine / Max Inner Product strategy
    db = FAISS.from_texts(texts, embeddings, metadatas=metadatas, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)
    
    # Save the index to local file system
    logger.info("Saving FAISS index locally to: %s", faiss_db_path)
    db.save_local(faiss_db_path)
    logger.info("FAISS database successfully saved!")

# --- PROCESSING TRIGGER ---

if process_button:
    logger.info("Indexing button clicked in Streamlit UI.")
    with st.spinner("Reading and indexing your PDFs..."):
        try:
            # Step 1: Extract and chunk PDF content
            chunks = extract_chunks_from_pdfs(uploaded_files)
            
            if not chunks:
                logger.warning("No chunks were generated from the uploaded PDFs.")
                st.warning("No readable text found in the uploaded documents.")
            else:
                if not voyage_key:
                    st.error("Please provide a Voyage AI API Key in the sidebar to process documents.")
                else:
                    # Step 2: Index to FAISS
                    index_documents_to_faiss(chunks, voyage_key)
                    st.success(f"Successfully processed {len(uploaded_files)} file(s) into {len(chunks)} chunks!")
                    st.session_state["db_ready"] = True
                    logger.info("Document ingestion pipeline finished successfully!")
        except Exception as e:
            logger.error("Error encountered during document ingestion: %s", str(e), exc_info=True)
            st.error(f"Error processing files: {str(e)}")

# --- CHAT & QUERY INTERFACE ---

if st.session_state.get("db_ready"):
    st.markdown("---")
    st.subheader("Chat Interface")
    
    # Initialize message history
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
        
    # Render existing messages in bubbles
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("citations"):
                st.markdown("**Sources Used:**")
                for citation in message["citations"]:
                    st.markdown(f"- {citation}")

    # Chat input box at the bottom
    user_query = st.chat_input("Ask a question about the uploaded documents:")
    
    if user_query:
        logger.info("Query received: '%s'", user_query)
        # Display user message instantly
        with st.chat_message("user"):
            st.write(user_query)
        st.session_state["messages"].append({"role": "user", "content": user_query})
        
        # Check if the query is a basic greeting
        is_greeting = user_query.lower().strip() in ["hi", "hello", "hey", "greetings", "good morning", "good afternoon", "hola"]
        
        with st.spinner("Searching and generating answer..."):
            try:
                # 1. Connect to local FAISS database
                embeddings = get_embedding_model(voyage_key)
                logger.info("Loading local FAISS database from %s...", faiss_db_path)
                vector_store = FAISS.load_local(faiss_db_path, embeddings, allow_dangerous_deserialization=True)
                
                citations = []
                context_text = ""
                unique_citations = []
                
                if is_greeting:
                    logger.info("Query identified as a greeting. Generating direct response.")
                    response_content = "Hello! I am your document Q&A assistant. How can I help you find information in the uploaded PDFs today?"
                else:
                    # Check if Anthropic API Key is set
                    if not os.environ.get("ANTHROPIC_API_KEY"):
                        logger.error("API Key missing: ANTHROPIC_API_KEY not found in environment.")
                        response_content = "Please provide a valid Anthropic API Key in the sidebar or env variables to ask factual questions."
                    else:
                        # 2. Retrieve top 4 relevant context chunks with a similarity score threshold
                        logger.info("Performing vector similarity search with relevance scores in FAISS...")
                        docs_with_scores = vector_store.similarity_search_with_relevance_scores(user_query, k=4)
                        
                        score_threshold = 0.25
                        retrieved_docs = []
                        for doc, score in docs_with_scores:
                            logger.info("Retrieved chunk from %s (Page %s) with relevance score: %.4f", doc.metadata.get("source"), doc.metadata.get("page"), score)
                            if score >= score_threshold:
                                retrieved_docs.append(doc)
                                
                        logger.info("Retrieved %d matching chunk(s) meeting relevance threshold (>= %.2f)", len(retrieved_docs), score_threshold)
                        
                        if retrieved_docs:
                            context_list = []
                            for idx, doc in enumerate(retrieved_docs, 1):
                                source_name = doc.metadata.get("source", "Unknown Doc")
                                page_num = doc.metadata.get("page", "?")
                                context_list.append(f"--- Context Segment {idx} (Source: {source_name}, Page: {page_num}) ---\n{doc.page_content}")
                                citations.append(f"{source_name} (Page {page_num})")
                                logger.info("Retrieved chunk %d source: %s (Page %s)", idx, source_name, page_num)
                            context_text = "\n\n".join(context_list)
                        
                        # 3. Define LLM and Prompt
                        logger.info("Initializing Anthropic Claude model (claude-haiku-4-5-20251001) with structured output")
                        llm = ChatAnthropic(model="claude-haiku-4-5-20251001", temperature=0.2)
                        structured_llm = llm.with_structured_output(AnswerWithCitations)
                        
                        system_prompt = (
                            "You are a helpful Q&A assistant. "
                            "Your job is to answer the user's question using ONLY the provided contexts below. "
                            "If the answer cannot be found in the context, say 'I cannot find the answer in the uploaded documents.' "
                            "Do not make up facts. Keep the answer clear, detailed, and factual.\n\n"
                            f"--- Context Begin ---\n{context_text}\n--- Context End ---\n\n"
                            f"Question: {user_query}\nAnswer:"
                        )
                        
                        # 4. Get response
                        logger.info("Invoking LLM for generating structured answer based on context...")
                        structured_response = structured_llm.invoke(system_prompt)
                        response_content = structured_response.answer
                        unique_citations = sorted(list(set(structured_response.citations)))
                        logger.info("LLM generation successful.")
                
                # 5. Display assistant message bubble
                with st.chat_message("assistant"):
                    st.write(response_content)
                    if unique_citations:
                        st.markdown("**Sources Used:**")
                        for citation in unique_citations:
                            st.markdown(f"- {citation}")
                            
                # Save assistant response to session history
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": response_content,
                    "citations": unique_citations
                })
                
                # Trigger rerun to show updated chat history properly
                st.rerun()
                
            except AssertionError as ae:
                logger.error("FAISS dimension mismatch or assertion error: %s", str(ae), exc_info=True)
                st.error("The existing vector database dimension does not match the current embedding model. "
                         "Please click the 'Clear DB & Reset' button in the sidebar to reset the index, "
                         "then upload and process your documents again.")
            except Exception as e:
                logger.error("Error occurred during answer generation pipeline: %s", str(e), exc_info=True)
                st.error(f"Error generating answer: {str(e)}")
else:
    st.info("Upload PDF files and click 'Process & Index Documents' in the sidebar to start asking questions.")
