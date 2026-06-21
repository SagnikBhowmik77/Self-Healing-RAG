import os
import time
from typing import List, Dict, Any
from fastapi import UploadFile
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import settings
import pypdf

# Initialize local embeddings (all-MiniLM-L6-v2 runs fast locally)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Initialize chroma client
vectorstore = Chroma(
    collection_name="self_healing_rag",
    embedding_function=embeddings,
    persist_directory=settings.CHROMA_PERSIST_DIR
)

# Text splitter for chunking documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True
)

def summarize_document(text: str) -> str:
    """Generates a brief 1-2 sentence context summary of the document using Llama."""
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate
    
    # Extract the first 1500 words approx to summarize
    sample_text = " ".join(text.split()[:1500])
    if not sample_text.strip():
        return "General document context."
        
    llm = ChatGroq(
        temperature=0.0,
        model_name=settings.GROQ_MODEL,
        groq_api_key=settings.GROQ_API_KEY
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert document summarizer. Write a concise, 1-2 sentence summary of this document "
                   "that provides the core context (e.g., subject matter, target organization, purpose, or dates). "
                   "This summary will be prepended to chunks of the document to help a vector search model "
                   "understand the overall context of the chunk. Keep it extremely brief and high-level."),
        ("human", "Document content sample:\n{text}\n\nConcise 1-2 sentence context summary:")
    ])
    
    try:
        chain = prompt | llm
        res = chain.invoke({"text": sample_text})
        return res.content.strip()
    except Exception as e:
        print(f"Error generating document summary: {str(e)}")
        return "General document context"

def add_document(file_name: str, file_content: bytes) -> Dict[str, Any]:
    """Parses, chunks, and indexes a file's content in the Chroma vector database."""
    # Write temporary file to parse
    temp_dir = "./temp"
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, file_name)
    
    with open(temp_path, "wb") as f:
        f.write(file_content)
        
    try:
        # Load document text depending on file extension
        text = ""
        if file_name.endswith(".pdf"):
            reader = pypdf.PdfReader(temp_path)
            for page in reader.pages:
                text += page.extract_text() or ""
        elif file_name.endswith((".txt", ".md")):
            text = file_content.decode("utf-8", errors="ignore")
        else:
            raise ValueError("Unsupported file format. Please upload PDF, TXT, or MD.")
            
        if not text.strip():
            raise ValueError("Document appears to be empty or contains unreadable text.")
            
        # Generate document summary for contextual chunking
        summary = summarize_document(text)
        
        # Chunk text
        chunks = text_splitter.create_documents(
            texts=[text],
            metadatas=[{"source": file_name, "uploaded_at": time.time(), "summary": summary}]
        )
        
        # Prepend situational context to each chunk's page content
        for chunk in chunks:
            chunk.page_content = f"[Document Context: {summary}]\n\n{chunk.page_content}"
        
        # Add chunks to vector store
        vectorstore.add_documents(chunks)
        
        return {
            "success": True,
            "filename": file_name,
            "chunks_count": len(chunks),
            "chars_count": len(text),
            "summary": summary
        }
    finally:
        # Cleanup temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

def list_documents() -> List[Dict[str, Any]]:
    """Returns a list of all uniquely indexed documents in ChromaDB with their counts."""
    # Get all metadata from the database
    db_data = vectorstore.get(include=["metadatas"])
    metadatas = db_data.get("metadatas", [])
    
    doc_stats = {}
    for meta in metadatas:
        source = meta.get("source", "unknown")
        uploaded_at = meta.get("uploaded_at", 0)
        
        if source not in doc_stats:
            doc_stats[source] = {
                "filename": source,
                "chunks_count": 0,
                "uploaded_at": uploaded_at
            }
        doc_stats[source]["chunks_count"] += 1
        
    return list(doc_stats.values())

def delete_document(filename: str) -> bool:
    """Deletes all chunks associated with the specified filename from the vector store."""
    # Get IDs of documents matching the filename
    db_data = vectorstore.get(include=["metadatas"])
    ids_to_delete = []
    
    for i, meta in enumerate(db_data.get("metadatas", [])):
        if meta.get("source") == filename:
            ids_to_delete.append(db_data["ids"][i])
            
    if ids_to_delete:
        vectorstore.delete(ids=ids_to_delete)
        return True
    return False

import math
import re

class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.documents = []  # list of dicts: {"id": str, "content": str, "metadata": dict, "tokens": list}
        self.doc_freqs = {}  # term -> document count freqs
        self.avg_doc_len = 0.0

    def tokenize(self, text: str):
        # Simple word tokenizer
        return re.findall(r'\w+', text.lower())

    def update_corpus(self, documents):
        self.documents = []
        self.doc_freqs = {}
        total_len = 0
        
        for doc in documents:
            tokens = self.tokenize(doc["content"])
            doc_entry = {
                "id": doc["id"],
                "content": doc["content"],
                "metadata": doc["metadata"],
                "tokens": tokens,
                "len": len(tokens)
            }
            self.documents.append(doc_entry)
            total_len += len(tokens)
            
            unique_terms = set(tokens)
            for term in unique_terms:
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
                
        N = len(self.documents)
        self.avg_doc_len = total_len / N if N > 0 else 0.0

    def get_scores(self, query: str):
        query_terms = self.tokenize(query)
        scores = {}
        N = len(self.documents)
        
        for doc in self.documents:
            score = 0.0
            doc_len = doc["len"]
            
            for term in query_terms:
                if term not in self.doc_freqs:
                    continue
                tf = doc["tokens"].count(term)
                if tf == 0:
                    continue
                    
                n_q = self.doc_freqs[term]
                idf = math.log((N - n_q + 0.5) / (n_q + 0.5) + 1.0)
                
                num = tf * (self.k1 + 1)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len if self.avg_doc_len > 0 else 1.0))
                score += idf * (num / denom)
                
            scores[doc["id"]] = score
        return scores

def get_document_text(filename: str) -> str:
    """Retrieves the full content of all chunks associated with a filename from the vector store."""
    db_data = vectorstore.get(include=["documents", "metadatas"])
    contents = db_data.get("documents", []) or []
    metadatas = db_data.get("metadatas", []) or []
    
    matched_chunks = []
    for i, meta in enumerate(metadatas):
        if meta.get("source") == filename:
            start_index = meta.get("start_index", i)
            matched_chunks.append((start_index, contents[i]))
            
    # Sort chunks in original document order
    matched_chunks.sort(key=lambda x: x[0])
    
    full_text = "\n\n".join([chunk[1] for chunk in matched_chunks])
    return full_text

def retrieve_chunks_hybrid(query: str, k: int = 15) -> List[Dict[str, Any]]:
    """Retrieves top k chunks using lexical BM25 and semantic dense search fused with RRF."""
    # 1. Get all document chunks from Chroma DB for the BM25 index
    db_data = vectorstore.get(include=["documents", "metadatas"])
    ids = db_data.get("ids", []) or []
    contents = db_data.get("documents", []) or []
    metadatas = db_data.get("metadatas", []) or []
    
    if not ids:
        return []
        
    docs = []
    for i in range(len(ids)):
        docs.append({
            "id": ids[i],
            "content": contents[i],
            "metadata": metadatas[i]
        })
        
    bm25 = BM25Index()
    bm25.update_corpus(docs)
    bm25_scores = bm25.get_scores(query)
    
    # Sort docs by BM25 score
    bm25_ranked = sorted(
        [(doc_id, score) for doc_id, score in bm25_scores.items() if score > 0],
        key=lambda x: x[1],
        reverse=True
    )
    
    # 2. Get dense search results from Chroma (with distance scores)
    # Use standard similarity search to fetch up to 15 results
    dense_results = vectorstore.similarity_search_with_relevance_scores(query, k=15)
    
    # 3. Apply Reciprocal Rank Fusion (RRF)
    dense_ranked = []
    for doc, score in dense_results:
        matched_id = None
        for item in docs:
            if item["content"] == doc.page_content:
                matched_id = item["id"]
                break
        if matched_id:
            dense_ranked.append(matched_id)
            
    bm25_ranked_ids = [doc_id for doc_id, _ in bm25_ranked]
    
    rrf_scores = {}
    constant = 60
    
    # Score BM25 ranks
    for rank, doc_id in enumerate(bm25_ranked_ids):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (constant + rank + 1)
        
    # Score Dense ranks
    for rank, doc_id in enumerate(dense_ranked):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (constant + rank + 1)
        
    # Sort docs by RRF score
    fused_ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    
    results = []
    for doc_id, rrf_score in fused_ranked[:k]:
        target_doc = next((d for d in docs if d["id"] == doc_id), None)
        if target_doc:
            results.append({
                "content": target_doc["content"],
                "source": target_doc["metadata"].get("source", "unknown"),
                "score": float(rrf_score)
            })
            
    return results

def retrieve_chunks(query: str, k: int = 4) -> List[Dict[str, Any]]:
    """Retrieves top k matching document chunks from the vector database using Hybrid Search."""
    return retrieve_chunks_hybrid(query, k=k)
