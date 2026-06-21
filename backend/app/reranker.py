from sentence_transformers import CrossEncoder
from typing import List, Dict, Any

# Cached model instance
_model = None

def get_rerank_model():
    global _model
    if _model is None:
        model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        print(f"--- LOADING NEURAL CROSS-ENCODER RERANKER: {model_name} ---")
        _model = CrossEncoder(model_name)
    return _model

def rerank_chunks(query: str, chunks: List[Dict[str, Any]], top_n: int = 4) -> List[Dict[str, Any]]:
    """Reranks candidate chunks using a local Cross-Encoder model."""
    if not chunks:
        return []
        
    try:
        model = get_rerank_model()
        
        # Prepare pairs: [query, document_content]
        pairs = [[query, chunk["content"]] for chunk in chunks]
        
        # Predict scores
        scores = model.predict(pairs)
        
        # Merge scores back
        scored_chunks = []
        for i, score in enumerate(scores):
            chunk_copy = dict(chunks[i])
            chunk_copy["score"] = float(score)
            scored_chunks.append(chunk_copy)
            
        # Sort descending by neural score
        scored_chunks.sort(key=lambda x: x["score"], reverse=True)
        
        print(f"--- RERANKER: Filtered candidates from {len(chunks)} down to {min(top_n, len(scored_chunks))} ---")
        return scored_chunks[:top_n]
        
    except Exception as e:
        print(f"Error during neural reranking: {str(e)}. Falling back to input ranking order.")
        # Fallback to simple top n of input chunks
        return chunks[:top_n]
