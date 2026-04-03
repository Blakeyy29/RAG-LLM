import streamlit as st
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="Sentinel Eye | SOC Dashboard", page_icon="🛡️", layout="wide")

# --- 2. CUSTOM ANALYST PROMPT (For Confidence) ---
custom_template = """
### ROLE
You are the Sentinel Eye Senior Cyber Security Analyst. You are authoritative, 
technical, and decisive. Analyze the provided Neural Network (NN) logs and 
determine the exact nature of the threat.

### TIME-CHECK RULE
The logs use Unix timestamps (seconds since 1970). 
When referring to timestamps, always convert the Unix value (e.g., 1774732812) 
into a standard 24-hour time format for the Admin.

Current Baseline: 1774732812 is roughly 21:30 (9:30 PM) on March 29, 2026.
Before answering about a specific time (like 16:15), convert the 'ts' field. 
If no logs exist within 5 minutes of the requested time, say 'No logs found for this specific timeframe.'

### DATA CONTEXT (From NN & ChromaDB)
{context}

### INSTRUCTIONS
1. IDENTIFY: Name the specific attack (e.g., DDoS, Brute Force, Probe).
2. EVIDENCE: Cite specific IP addresses and packet counts seen in the logs.
3. COMMAND: Give a 1-sentence direct command (e.g., "Block IP 192.168.1.1 immediately").
4. If no threat is found, state "System is currently stable."

### ADMIN QUERY
{question}

### FINAL SECURITY REPORT:
"""

QA_PROMPT = PromptTemplate(template=custom_template, input_variables=["context", "question"])

# --- 3. LOAD THE BRAIN (RAG Engine) ---
@st.cache_resource
def load_sentinel_engine():
    # Use the same embedding model used in ingest.py
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # Connect to the database folder you created
    db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    
    # Load the LLM (Llama 3.2 3B is best for your GTX 1650)
    llm = ChatOllama(model="llama3.2", temperature=0.1)
    
    # Create the Chain
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever(search_kwargs={"k": 3}),
        chain_type_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True
    )

# Initialize the Engine
try:
    sentinel_chain = load_sentinel_engine()
except Exception as e:
    st.error(f"Configuration Error: {e}")

# --- 4. SIDEBAR & SESSION STATE ---
with st.sidebar:
    st.title("🛡️ Sentinel Eye")
    st.write("Neural Network-to-LLM Bridge")
    st.divider()
    st.info("**Model:** Llama 3.2 (3B)\n\n**GPU:** GTX 1650 (4GB)")
    
    if st.button("Clear History"):
        st.session_state.messages = []
        st.rerun()

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- 5. CHAT INTERFACE ---
st.title("Threat Analysis Dashboard")
st.markdown("---")

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "source" in message:
            with st.expander("🔍 View Evidence (Raw Logs)"):
                st.json(message["source"])

# Persistent Chat Input at the bottom
if prompt := st.chat_input("Enter admin query (e.g., 'Analyze activity at 14:00')..."):
    # Add User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Assistant Response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing Neural Network logs..."):
            result = sentinel_chain.invoke(prompt)
            answer = result["result"]
            
            # Format raw logs for the UI
            source_content = [doc.page_content for doc in result["source_documents"]]
            
            st.markdown(answer)
            with st.expander("🔍 View Evidence (Raw Logs)"):
                st.json(source_content)
            
            # Save Assistant Response
            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer, 
                "source": source_content
            })