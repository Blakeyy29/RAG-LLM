import streamlit as st
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# --- PAGE CONFIG ---
st.set_page_config(page_title="Sentinel Eye IDS", page_icon="🛡️", layout="wide")

# --- STYLE ---
st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    .stChatFloatingInputContainer { background-color: #0e1117; }
    </style>
    """, unsafe_content_safe=True)

# --- 1. LLM & RAG SETUP (Backend) ---
@st.cache_resource
def init_sentinel_engine():
    # Use Llama 3.2 3B for speed on GTX 1650
    llm = ChatOllama(model="llama3.2", temperature=0.1)
    
    # Connect to ChromaDB (Ensure path matches teammate's folder)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    
    # Custom Security Expert Prompt
    template = """You are the Sentinel Eye AI Security Analyst. 
    Use the provided IDS logs to explain the threat. If the logs are insufficient, 
    state that clearly. Provide a 'Recommended Action' at the end.

    LOG CONTEXT: {context}
    QUESTION: {question}
    ANALYSIS:"""
    
    QA_PROMPT = PromptTemplate(template=template, input_variables=["context", "question"])

    # Create the Chain
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True
    )

# Initialize the engine
try:
    sentinel_chain = init_sentinel_engine()
except Exception as e:
    st.error(f"Error connecting to ChromaDB: {e}")

# --- 2. SIDEBAR (Status Panel) ---
with st.sidebar:
    st.title("🛡️ Sentinel Eye")
    st.status("System: Operational", state="complete")
    st.divider()
    st.info("**Model:** Llama 3.2 (3B)\n\n**Hardware:** GTX 1650 (4GB)\n\n**Vector Store:** ChromaDB")
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# --- 3. CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Ask about an IP, attack type, or log event..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing logs..."):
            result = sentinel_chain.invoke(prompt)
            response = result["result"]
            sources = result["source_documents"]
            
            st.markdown(response)
            
            # Show the "RAG Proof" (The logs retrieved)
            with st.expander("🔍 View Raw Source Logs (ChromaDB)"):
                for doc in sources:
                    st.code(doc.page_content, language="text")
            
            st.session_state.messages.append({"role": "assistant", "content": response})