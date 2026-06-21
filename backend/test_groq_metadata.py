from langchain_groq import ChatGroq
from app.config import settings
import os

llm = ChatGroq(
    temperature=0.0,
    model_name=settings.GROQ_MODEL,
    groq_api_key=settings.GROQ_API_KEY
)

res = llm.invoke("Hi")
print("Response type:", type(res))
print("Has usage_metadata:", hasattr(res, "usage_metadata"))
if hasattr(res, "usage_metadata"):
    print("usage_metadata value:", res.usage_metadata)
print("Has response_metadata:", hasattr(res, "response_metadata"))
if hasattr(res, "response_metadata"):
    print("response_metadata value:", res.response_metadata)
