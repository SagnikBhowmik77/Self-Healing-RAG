import os
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    # API settings
    PORT: int = int(os.getenv("PORT", 8000))
    HOST: str = os.getenv("HOST", "0.0.0.0")
    CORS_ORIGINS: str = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000")
    
    # LLM Settings
    # Try both GROQ_API_KEY and GROK_API_KEY
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY") or os.getenv("GROK_API_KEY") or ""
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    
    # Chroma DB Settings
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./db/chroma")
    
    # Model selections
    # We will use llama-3.1-8b-instant as it is fast, free on Groq, and highly capable of structured output.
    GROQ_MODEL: str = "llama-3.1-8b-instant"

    class Config:
        case_sensitive = True

settings = Settings()

# Make sure Chroma persistence directory exists
os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
