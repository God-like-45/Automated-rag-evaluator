import json
import pypdf
import streamlit as st
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from src.config import Config
from src.rag import rag_engine
from src.evaluator import RAGEvaluator
from src.guardrails import RAGGuardrails

# Configure Page Layout
st.set_page_config(
    page_title="Automated RAG Evaluation Engine", 
    page_icon="🤖", 
    layout="wide"
)

# Cached LLM Q&A Extractor (Prevents re-calling API on every UI click)
@st.cache_data(show_spinner="🤖 Groq Llama 3.3 is analyzing document and extracting Q&A test pairs...")
def extract_qa_with_llm(text_content: str):
    try:
        llm = ChatGroq(
            model=Config.LLM_MODEL,
            groq_api_key=Config.GROQ_API_KEY,
            temperature=0.0,
            model_kwargs={"response_format": {"type": "json_object"}}
        )
        
        # Take the first 12,000 characters for rapid UI parsing
        truncated_text = text_content[:12000]
        
        prompt = f"""
        You are an expert AI data engineer. Analyze the following document text and extract exactly 3 to 5 challenging, factual Question and Ground Truth Answer pairs based strictly on the text.
        
        Document Text:
        {truncated_text}
        
        Return a valid JSON object containing a single key "qa_pairs" which maps to a list of objects with "question" and "ground_truth" keys.
        """
        response = llm.invoke(prompt)
        data = json.loads(response.content)
        return data.get("qa_pairs", [])
    except Exception as e:
        st.sidebar.error(f"LLM Extraction Error: {str(e)}")
        return []

# Header Section
st.title("🤖 Automated RAG & LLM Evaluation Engine")
st.markdown("""
This interactive demo tests domain-specific retrieval, enforces safety guardrails against prompt injection, 
and runs an **LLM-as-a-Judge (Ragas + Groq Llama 3.3)** to evaluate hallucination rates in real time.
""")
st.divider()

# Sidebar: File Uploader & Auto-Population Controls
with st.sidebar:
    st.header("📂 Upload Custom Knowledge Base")
    uploaded_file = st.file_uploader("Upload a PDF or TXT file to query:", type=["pdf", "txt"])
    
    extracted_qa = []
    
    if uploaded_file is not None:
        # 1. Read Text based on file type
        if uploaded_file.name.endswith(".pdf"):
            reader = pypdf.PdfReader(uploaded_file)
            raw_text = "".join([page.extract_text() for page in reader.pages if page.extract_text()])
        else:
            raw_text = uploaded_file.read().decode("utf-8")
            
        if raw_text.strip():
            # 2. Split and Vectorize into Qdrant
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
            custom_chunks = text_splitter.split_text(raw_text)
            rag_engine.vector_store.add_texts(custom_chunks)
            st.success(f"Indexed {len(custom_chunks)} chunks from `{uploaded_file.name}` into Qdrant!")
            
            # 3. Method 3: Auto-Extract Q&A Pairs
            st.divider()
            st.subheader("💡 Auto-Detected Test Questions")
            extracted_qa = extract_qa_with_llm(raw_text)
            
            if extracted_qa:
                st.caption("Select a question detected by Llama 3.3 to auto-fill the evaluation form:")
            else:
                st.warning("Could not automatically detect Q&A pairs. You can still type queries manually!")
        else:
            st.error("Could not extract text from this file. It may be a scanned image.")

    st.divider()
    st.header("⚙️ Architecture Stack")
    st.markdown("""
    * **Vector DB:** Qdrant (In-Memory)
    * **Embeddings:** HuggingFace `bge-small`
    * **LLM:** Groq `llama-3.3-70b`
    * **Judge:** Ragas v0.2
    * **Guardrails:** Regex & Fallback Detectors
    """)

# Main UI: Setup Auto-Fill Defaults
default_q = "What was Company X's revenue in Q3 2023?"
default_gt = "Company X recorded a total revenue of $45.2 million in Q3 2023."

# If Q&A pairs were detected, render a SelectBox to override defaults
if extracted_qa:
    options_list = [{"question": "✏️ Type custom query manually...", "ground_truth": ""}] + extracted_qa
    selected_pair = st.selectbox(
        "🎯 Choose an auto-extracted test question from your document:",
        options=options_list,
        format_func=lambda x: x["question"]
    )
    
    # Override defaults if user picked a detected question
    if selected_pair["question"] != "✏️ Type custom query manually...":
        default_q = selected_pair["question"]
        default_gt = selected_pair["ground_truth"]

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("1️⃣ Ask a Domain Question")
    user_query = st.text_input(
        "Enter your query against the knowledge base:", 
        value=default_q
    )
    
    ground_truth = st.text_input(
        "Enter Ground Truth Answer (Optional - required for Ragas scoring):",
        value=default_gt
    )

with col2:
    st.subheader("Controls")
    st.write("")
    run_button = st.button("🚀 Execute RAG & Evaluate", type="primary", use_container_width=True)

# Execution Logic
if run_button and user_query:
    st.divider()
    
    # Step A: Check Guardrails
    with st.status("🔍 Executing Pipeline...", expanded=True) as status:
        st.write("🛡️ Checking input against safety guardrails...")
        is_valid, reason = RAGGuardrails.validate_input(user_query)
        
        if not is_valid:
            status.update(label="🚨 Guardrail Blocked Execution!", state="error")
            st.error(f"**Security Alert:** Query blocked by guardrails. Reason: `{reason}`")
            st.stop()
            
        st.write("📚 Searching Qdrant vector database and generating answer via Groq...")
        result = rag_engine.query(user_query)
        
        status.update(label="✅ Retrieval & Generation Complete!", state="complete")

    # Step B: Display Answer & Contexts
    res_col1, res_col2 = st.columns([1, 1])
    
    with res_col1:
        st.subheader("💡 Generated Response")
        st.success(result["answer"])
        
    with res_col2:
        st.subheader("📄 Retrieved Vector Contexts")
        with st.expander("View Top-K Retrieved Document Chunks", expanded=True):
            for idx, ctx in enumerate(result["contexts"], 1):
                st.markdown(f"**Chunk {idx}:**\n> {ctx}")
                st.divider()

    # Step C: Live LLM-as-a-Judge Evaluation
    if ground_truth.strip():
        st.subheader("📊 Live Ragas LLM-as-a-Judge Evaluation")
        with st.spinner("🤖 Llama 3.3 is grading Faithfulness, Recall, and Relevancy..."):
            eval_payload = [{
                "question": user_query,
                "answer": result["answer"],
                "contexts": result["contexts"],
                "ground_truth": ground_truth
            }]
            
            evaluator = RAGEvaluator()
            scores = evaluator.evaluate_pipeline(eval_payload)
            
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Faithfulness (No Hallucinations)", f"{scores.get('faithfulness', 0):.2f}")
            m_col2.metric("Answer Relevancy", f"{scores.get('answer_relevancy', 0):.2f}")
            m_col3.metric("Context Recall", f"{scores.get('context_recall', 0):.2f}")
            m_col4.metric("Context Precision", f"{scores.get('context_precision', 0):.2f}")