"""
הגדרות לפרויקט RAG
"""
import os
from pathlib import Path

# נתיבים
BASE_DIR = Path(__file__).parent
DOCUMENTS_DIR = BASE_DIR / "documents"
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_PATH = DATA_DIR / "vector_store"

# יצירת תיקיות אם לא קיימות
DOCUMENTS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
VECTOR_DB_PATH.mkdir(exist_ok=True)

# הגדרות Embeddings
# מודל מקומי עם תמיכה בעברית
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# אלטרנטיבות:
# EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2" # (איכות טובה יותר, איטי יותר)
# EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2" (אנגלית בלבד, מהיר יותר)

# הגדרות Chunking
CHUNK_SIZE = 1000  # מספר תווים בכל chunk
CHUNK_OVERLAP = 200  # חפיפה בין chunks

# הגדרות Semantic Chunking (אם משתמשים ב-SemanticChunker)
SEMANTIC_CHUNK_THRESHOLD = 0.8  # סף דמיון לחלוקה סמנטית (0-1, גבוה יותר = פחות חלוקות)

# הגדרות MMR (Maximal Marginal Relevance) לאחזור
USE_MMR = True  # האם להשתמש ב-MMR במקום similarity search רגיל
MMR_LAMBDA = 0.5  # איזון בין רלוונטיות למגוון (0.0 = מגוון מקסימלי, 1.0 = רלוונטיות מקסימלית)

# סוג חלוקה: "semantic", "sentence_aware", "recursive"
CHUNKING_METHOD = "semantic"  # default: semantic chunking

# Vector Database
COLLECTION_NAME = "documents"

# הגדרות LLM (לשימוש מאוחר יותר)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = "meta-llama/llama-3.1-70b-versatile"  # או מודל אחר

