import os

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ChromaDB persistence directory
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")

# Path to knowledge base documents
DATA_DIR = os.path.join(BASE_DIR, "data")

# Escalation Confidence Threshold
# If the top retrieved document score falls below this threshold, the conversation is escalated.
ESCALATION_CONFIDENCE_THRESHOLD = 0.45

# Gemini Model settings
CLASSIFIER_MODEL = 'gemini-2.5-flash' # Using 2.5 flash as per standard stable model or gemini-2.5-flash-preview-09-2025 if preferred, but gemini-2.5-flash is safer
GENERATOR_MODEL = 'gemini-2.5-flash'
EMBEDDING_MODEL = 'gemini-embedding-001'

# Document Chunking Settings
CHUNK_SIZE = 400
CHUNK_OVERLAP = 40
TOP_K_RETRIEVAL = 3
