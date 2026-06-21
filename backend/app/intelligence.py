import json
import traceback
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from app.config import settings
import networkx as nx

# In-memory storage for intelligence data
document_intelligence = {}

class SuggestedQueries(BaseModel):
    summary: str = Field(description="A 3-sentence global summary of the document's main points.")
    queries: List[str] = Field(description="A list of exactly 3 highly relevant questions that a user might ask about this document.")

class KnowledgeEntity(BaseModel):
    id: str = Field(description="The unique name or identifier of the entity (e.g. 'John Doe', 'OpenAI', 'RAG').")
    type: str = Field(description="The type of the entity (e.g. 'Person', 'Organization', 'Concept', 'Technology').")

class KnowledgeRelationship(BaseModel):
    source: str = Field(description="The ID of the source entity.")
    target: str = Field(description="The ID of the target entity.")
    relation: str = Field(description="The relationship between source and target (e.g. 'FOUNDED', 'USES', 'DEPENDS_ON').")

class KnowledgeGraph(BaseModel):
    entities: List[KnowledgeEntity]
    relationships: List[KnowledgeRelationship]

def generate_document_intelligence(filename: str, content: str):
    """Background task to generate a summary, suggested queries, and a knowledge graph."""
    try:
        print(f"--- GENERATING INTELLIGENCE FOR {filename} ---")
        llm = ChatGroq(
            temperature=0.0,
            model_name=settings.GROQ_MODEL,
            groq_api_key=settings.GROQ_API_KEY,
            max_retries=2
        )

        # 1. Summary & Queries
        prompt_summary = ChatPromptTemplate.from_messages([
            ("system", "You are an intelligence agent. Analyze the document text and provide a concise 3-sentence summary and exactly 3 suggested user queries."),
            ("human", "Document text:\n\n{text}")
        ])
        
        # We take the first 15,000 characters to avoid huge context windows for intelligence gathering
        truncated_text = content[:15000] if isinstance(content, str) else content.decode('utf-8', errors='ignore')[:15000]
        
        chain_summary = prompt_summary | llm.with_structured_output(SuggestedQueries)
        summary_result = chain_summary.invoke({"text": truncated_text})

        # 2. Knowledge Graph Extraction
        prompt_kg = ChatPromptTemplate.from_messages([
            ("system", "You are a Knowledge Graph extraction engine. Extract up to 15 key entities and up to 15 relationships between them from the provided text.\n"
                       "Entities can be concepts, technologies, people, or organizations."),
            ("human", "Extract the knowledge graph from this text:\n\n{text}")
        ])
        
        chain_kg = prompt_kg | llm.with_structured_output(KnowledgeGraph)
        kg_result = chain_kg.invoke({"text": truncated_text})
        
        # Store in memory
        document_intelligence[filename] = {
            "summary": summary_result.summary,
            "suggested_queries": summary_result.queries,
            "knowledge_graph": {
                "nodes": [{"id": e.id, "group": e.type} for e in kg_result.entities],
                "links": [{"source": r.source, "target": r.target, "label": r.relation} for r in kg_result.relationships]
            }
        }
        print(f"--- INTELLIGENCE GENERATED FOR {filename} ---")
        
    except Exception as e:
        print(f"Failed to generate intelligence for {filename}: {e}")
        traceback.print_exc()

def get_document_intelligence(filename: str) -> Dict[str, Any]:
    """Retrieves intelligence data for a given document."""
    return document_intelligence.get(filename, {})

def get_full_knowledge_graph() -> Dict[str, Any]:
    """Combines all document knowledge graphs into a single graph."""
    nodes = []
    links = []
    seen_nodes = set()
    seen_links = set()
    
    for filename, intel in document_intelligence.items():
        if "knowledge_graph" in intel:
            kg = intel["knowledge_graph"]
            for node in kg.get("nodes", []):
                if node["id"] not in seen_nodes:
                    nodes.append(node)
                    seen_nodes.add(node["id"])
            for link in kg.get("links", []):
                link_sig = f"{link['source']}->{link['label']}->{link['target']}"
                if link_sig not in seen_links:
                    links.append(link)
                    seen_links.add(link_sig)
                    
    return {"nodes": nodes, "links": links}
