import os
import chromadb
import hashlib
import pymupdf
import shutil

RAW_FOLDER = "data/raw_documents"
DB_FOLDER = "chroma_db"
COLLECTION_NAME = "atc_knowledge"
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300

def chunk_text(text, source, page_num, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append({
            "text": text[start:end],
            "source": source,
            "page": str(page_num),
            "chunk_id": hashlib.md5(f"{source}_{page_num}_{start}".encode()).hexdigest()
        })
        start += chunk_size - chunk_overlap
    return chunks

def build_database():
    if os.path.exists(DB_FOLDER):
        shutil.rmtree(DB_FOLDER)
    
    client = chromadb.PersistentClient(path=DB_FOLDER)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    all_chunks = []
    
    print(f"Scanning '{RAW_FOLDER}' for PDF and MD files...")
    
    for filename in os.listdir(RAW_FOLDER):
        filepath = os.path.join(RAW_FOLDER, filename)
        
        if filename.lower().endswith(".pdf"):
            print(f"Processing PDF: {filename}")
            try:
                doc = pymupdf.open(filepath)
                for page in doc:
                    text = page.get_text().strip()
                    if text:
                        chunks = chunk_text(text, filename, page.number + 1)
                        all_chunks.extend(chunks)
                print(f"   Generated chunks across {len(doc)} pages")
            except Exception as e:
                print(f"   Error reading {filename}: {e}")
                
        elif filename.lower().endswith(".md"):
            print(f"Processing MD: {filename}")
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    text = f.read().strip()
                if text:
                    chunks = chunk_text(text, filename, "N/A (Markdown)")
                    all_chunks.extend(chunks)
                    print(f"   Generated chunks")
            except Exception as e:
                print(f"   Error reading {filename}: {e}")
    
    if all_chunks:
        print(f"Adding {len(all_chunks)} chunks to database...")
        for i in range(0, len(all_chunks), 500):
            batch = all_chunks[i:i + 500]
            collection.add(
                documents=[c["text"] for c in batch],
                metadatas=[{"source": c["source"], "page": c["page"]} for c in batch],
                ids=[c["chunk_id"] for c in batch]
            )
        print("Database built successfully with page references!")
    else:
        print("No PDF or MD files found or all files were empty")

if __name__ == "__main__":
    build_database()
