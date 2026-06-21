import json
import asyncio
from typing import Dict, Any, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.config import settings
from app.rag import add_document, list_documents, delete_document, get_document_text, retrieve_chunks_hybrid
from app.graph import app_graph
from app.intelligence import generate_document_intelligence, get_document_intelligence, get_full_knowledge_graph

app = FastAPI(
    title="Self-Healing RAG Pipeline API",
    description="Backend coordinator exposing document indexing and LangGraph cyclical execution streams.",
    version="1.0.0"
)

# CORS Middleware setup
origins = settings.CORS_ORIGINS.split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Schema definitions
class ChatRequest(BaseModel):
    question: str

class SteerRequest(BaseModel):
    thread_id: str
    steer_prompt: str

class RewindRequest(BaseModel):
    thread_id: str
    node_name: str
    state_update: Dict[str, Any]

# ── Document Management ──────────────────────────────────────────────────────

@app.post("/documents")
async def upload_doc(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Uploads and indexes a document (.pdf, .txt, or .md) into ChromaDB, triggering background intelligence extraction."""
    try:
        content = await file.read()
        res = add_document(file.filename, content)
        
        # Trigger background intelligence (Summary, Suggested Queries, Knowledge Graph)
        background_tasks.add_task(generate_document_intelligence, file.filename, content)
        
        return res
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/documents")
async def get_docs():
    """Lists all documents currently indexed in ChromaDB."""
    try:
        return list_documents()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/{filename}")
async def delete_doc(filename: str):
    """Deletes a document from the vector store."""
    try:
        success = delete_document(filename)
        if success:
            return {"success": True, "message": f"Document '{filename}' deleted successfully."}
        else:
            raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/{filename}/text")
async def get_doc_text(filename: str):
    """Retrieves the full content of a document by filename."""
    try:
        text = get_document_text(filename)
        if not text:
            raise HTTPException(status_code=404, detail=f"Document '{filename}' not found or has no content.")
        return {"filename": filename, "text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/{filename}/intelligence")
async def get_doc_intelligence(filename: str):
    """Retrieves generated summaries and suggested queries for a document."""
    intel = get_document_intelligence(filename)
    if not intel:
        return {"status": "processing"}
    return {"status": "complete", "data": intel}

@app.post("/documents/reanalyze-all")
async def reanalyze_all_documents(background_tasks: BackgroundTasks):
    """Triggers background intelligence extraction for ALL currently indexed documents.
    Use this when documents were uploaded before the intelligence feature was enabled."""
    try:
        docs = list_documents()
        if not docs:
            return {"message": "No documents found to analyze.", "count": 0}

        queued = []
        for doc in docs:
            filename = doc["filename"]
            text = get_document_text(filename)
            if text:
                background_tasks.add_task(generate_document_intelligence, filename, text.encode("utf-8"))
                queued.append(filename)

        return {
            "message": f"Intelligence extraction queued for {len(queued)} document(s). Wait 15-30 seconds per document, then refresh the Knowledge Graph.",
            "count": len(queued),
            "documents": queued
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── LangGraph Structure ─────────────────────────────────────────────────────

@app.get("/graph/structure")
async def get_graph_structure():
    """Returns the visual graph nodes and edges to layout the UI visualization."""
    return {
        "nodes": [
            {"id": "retrieve", "label": "Document Retrieval", "description": "Fetches matching chunks from ChromaDB"},
            {"id": "grade_documents", "label": "Relevance Grader", "description": "Filters out irrelevant chunks"},
            {"id": "generate", "label": "Answer Generator", "description": "Synthesizes final or interim response"},
            {"id": "grade_generation", "label": "Critique & Healing Grader", "description": "Checks for hallucinations and query completion"},
            {"id": "transform_query", "label": "Query Transformer", "description": "Reformulates terms for search query"},
            {"id": "web_search", "label": "DuckDuckGo Search", "description": "Queries web index for fresh info"},
            {"id": "end", "label": "Resolved Answer", "description": "Outputs approved grounded answer"}
        ],
        "edges": [
            {"source": "retrieve", "target": "grade_documents"},
            {"source": "grade_documents", "target": "generate", "condition": "relevant"},
            {"source": "grade_documents", "target": "transform_query", "condition": "no_relevance"},
            {"source": "transform_query", "target": "web_search"},
            {"source": "web_search", "target": "retrieve"},
            {"source": "generate", "target": "grade_generation"},
            {"source": "grade_generation", "target": "generate", "condition": "hallucination"},
            {"source": "grade_generation", "target": "transform_query", "condition": "not_useful"},
            {"source": "grade_generation", "target": "end", "condition": "useful"}
        ]
    }

@app.get("/graph/knowledge")
async def get_knowledge_graph():
    """Returns the combined Knowledge Graph extracted from all uploaded documents."""
    return get_full_knowledge_graph()

# ── Agent Steering (HITL) ──────────────────────────────────────────────────

@app.post("/chat/steer")
async def steer_chat(request: SteerRequest):
    """Allows the user to submit steering guidance into an interrupted thread session."""
    config = {"configurable": {"thread_id": request.thread_id}}
    try:
        # Retrieve state snapshot to confirm session exists
        state_snapshot = app_graph.get_state(config)
        if not state_snapshot.values:
            raise HTTPException(status_code=404, detail="Thread session not found.")
            
        # Update the state with user override
        app_graph.update_state(config, {"user_override": request.steer_prompt})
        return {"success": True, "message": "Steering guidance injected successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/rewind")
async def rewind_chat(request: RewindRequest):
    """Rewinds state and updates values as if a specific node had just run."""
    config = {"configurable": {"thread_id": request.thread_id}}
    try:
        # Retrieve state snapshot to confirm session exists
        state_snapshot = app_graph.get_state(config)
        if not state_snapshot.values:
            raise HTTPException(status_code=404, detail="Thread session not found.")
            
        # Update graph state as if executed at node_name
        app_graph.update_state(config, request.state_update, as_node=request.node_name)
        return {"success": True, "message": f"Successfully rewound state to '{request.node_name}'."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents/suggest")
async def suggest_documents(query: str = Query(..., description="Query string typed by user")):
    """Returns autocomplete suggestions based on chunks retrieved from Chroma DB."""
    import re
    try:
        if not query.strip() or len(query.strip()) < 3:
            return []
        # Retrieve top 5 matching chunks
        chunks = retrieve_chunks_hybrid(query, k=5)
        suggestions = []
        seen = set()
        for chunk in chunks:
            content = chunk["content"]
            # Find lines or sentences matching the query
            sentences = re.split(r'[.!?\n]', content)
            for s in sentences:
                s = s.strip()
                if len(s) > 10 and len(s) < 100 and query.lower() in s.lower():
                    # Clean up layout artifacts
                    cleaned = re.sub(r'[\s•\-\*]+', ' ', s).strip()
                    if cleaned and cleaned not in seen:
                        seen.add(cleaned)
                        suggestions.append(cleaned)
                        if len(suggestions) >= 5:
                            break
            if len(suggestions) >= 5:
                break
        return suggestions[:5]
    except Exception as e:
        print(f"Suggestions error: {str(e)}")
        return []

# ── Agent Streaming ──────────────────────────────────────────────────────────

@app.get("/chat/stream")
async def stream_chat(
    question: str = Query(None, description="The user's query"),
    thread_id: str = Query(..., description="The session thread ID")
):
    """Streams the LangGraph execution flow node-by-node using Server-Sent Events (SSE)."""
    
    async def event_generator():
        config = {"configurable": {"thread_id": thread_id}}
        
        # If question is provided, it's a new conversation turn.
        # We initialize the inputs for the new turn.
        if question:
            # Check if there is existing state to preserve history
            current_state = app_graph.get_state(config)
            history = current_state.values.get("history", []) if current_state.values else []
            
            inputs = {
                "question": question,
                "generation": "",
                "documents": [],
                "loop_count": 0,
                "web_search": "no",
                "steps": [],
                "grader_results": [],
                "critique": "",
                "user_override": "",
                "next_action": "",
                "history": history,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_cost": 0.0,
                "latency": 0.0
            }
        else:
            # Resuming execution
            inputs = None
            
        try:
            active = True
            current_inputs = inputs
            
            while active:
                async for output in app_graph.astream(current_inputs, config=config):
                    for node_name, state_delta in output.items():
                        # Get full state values to send back the complete state to frontend
                        state_snapshot = app_graph.get_state(config)
                        state_values = state_snapshot.values or {}
                        
                        event_data = {
                            "node": node_name,
                            "state": {
                                "generation": state_values.get("generation", ""),
                                "documents": [
                                    {
                                        "content": doc["content"][:200] + "..." if len(doc["content"]) > 200 else doc["content"],
                                        "source": doc["source"],
                                        "score": doc.get("score", 0.0)
                                    }
                                    for doc in state_values.get("documents", []) or []
                                ],
                                "loop_count": state_values.get("loop_count", 0),
                                "web_search": state_values.get("web_search", "no"),
                                "steps": state_values.get("steps", []),
                                "grader_results": state_values.get("grader_results", []),
                                "critique": state_values.get("critique", ""),
                                "user_override": state_values.get("user_override", ""),
                                "prompt_tokens": state_values.get("prompt_tokens", 0),
                                "completion_tokens": state_values.get("completion_tokens", 0),
                                "total_cost": state_values.get("total_cost", 0.0),
                                "latency": state_values.get("latency", 0.0)
                            }
                        }
                        
                        yield f"event: node_complete\ndata: {json.dumps(event_data)}\n\n"
                        await asyncio.sleep(0.3)
                
                # Check current state to see if we interrupted
                state_snapshot = app_graph.get_state(config)
                if state_snapshot.next:
                    # We are interrupted. Let's see if we should auto-resume
                    loop_count = state_snapshot.values.get("loop_count", 0)
                    critique = state_snapshot.values.get("critique", "")
                    
                    if loop_count == 0 or not critique:
                        # Auto-resume
                        current_inputs = None
                        continue
                    else:
                        # We hit a critique/healing loop! Let's pause and wait for user steering
                        pause_data = {
                            "loop_count": loop_count,
                            "critique": critique,
                            "steps": state_snapshot.values.get("steps", []),
                            "grader_results": state_snapshot.values.get("grader_results", [])
                        }
                        yield f"event: paused\ndata: {json.dumps(pause_data)}\n\n"
                        active = False
                else:
                    # Reached END node
                    yield "event: complete\ndata: {}\n\n"
                    active = False
            
        except Exception as e:
            error_data = {"error": str(e)}
            yield f"event: error\ndata: {json.dumps(error_data)}\n\n"
            
    return StreamingResponse(event_generator(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
