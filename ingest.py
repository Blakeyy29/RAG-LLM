import json
import os
from datetime import datetime
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# 1. SETUP PATHS
log_folder = "./attack_logs"
persist_db = "./chroma_db"
embeddings = OllamaEmbeddings(model="nomic-embed-text")

all_docs = []

# 2. LOOP THROUGH EVERY FILE IN THE FOLDER
print(f"Scanning {log_folder}...")
for filename in os.listdir(log_folder):
    if filename.endswith(".json"):
        file_path = os.path.join(log_folder, filename)
        
        with open(file_path, 'r') as f:
            data = json.load(f)
            
        # Get top-level info
        attack_label = data.get("label", "Unknown")
        flows = data.get("raw_data", [])
        
        print(f"Processing {filename}: Found {len(flows)} flows...")

        # 3. MANUALLY SPLIT: Create a Document for every flow
        for entry in flows[:500]: 
            # --- TIME CONVERSION STEP ---
            raw_ts = entry.get("ts", 0)
            # This converts the Unix number to your local 24-hour format (e.g., 16:15)
            dt_object = datetime.fromtimestamp(raw_ts)
            human_time = dt_object.strftime('%H:%M') 
            full_readable = dt_object.strftime('%Y-%m-%d %H:%M:%S')

            # --- CONTENT INJECTION ---
            # We put the human time at the very start of the text the AI reads
            # This "grounds" the AI so it knows exactly when this log happened
            content = f"LOG TIME: {human_time} | DATA: {json.dumps(entry)}"
            
            # Create the metadata for filtering
            meta = {
                "source_file": filename,
                "attack_type": attack_label,
                "readable_time": full_readable,
                "query_time": human_time # Match for queries like "3 am" or "16:15"
            }
            
            all_docs.append(Document(page_content=content, metadata=meta))

# 4. EMBED AND STORE
if all_docs:
    print(f"Total chunks created: {len(all_docs)}. Starting embedding into ChromaDB...")
    
    # Delete old DB if it exists to avoid mixing data
    vectorstore = Chroma.from_documents(
        documents=all_docs,
        embedding=embeddings,
        persist_directory=persist_db
    )
    print("✅ SUCCESS: Database built with Time-Grounding!")
else:
    print("❌ No JSON files found in attack_logs folder.")