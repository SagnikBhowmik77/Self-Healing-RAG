from app.rag import vectorstore
import json

db_data = vectorstore.get(include=["documents", "metadatas"])
print("Total IDs:", len(db_data.get("ids", [])))
print("Total Documents:", len(db_data.get("documents", [])))
print("Total Metadatas:", len(db_data.get("metadatas", [])))

if len(db_data.get("metadatas", [])) > 0:
    print("Sample metadata:", db_data.get("metadatas", [])[0])
    
# Let's count unique sources
sources = set()
for m in db_data.get("metadatas", []):
    sources.add(m.get("source"))
print("All sources:", list(sources))
