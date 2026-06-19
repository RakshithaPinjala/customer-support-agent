# Persona Support Agent

A production-grade, intelligent customer support platform that adapts responses based on the customer's communication persona using RAG (Retrieval-Augmented Generation) and Gemini.

## Features

- **Persona Classification**: Detects whether the user is a Technical Expert, Frustrated User, or Business Executive and adapts the response tone automatically.
- **RAG Knowledge Base**: Uses ChromaDB and Gemini Embeddings to answer questions strictly grounded in your company's data.
- **Smart Escalation**: Automatically generates human handoff reports for sensitive topics (billing, legal) or when the AI lacks confidence in its answer.
- **Premium UI**: Features a handcrafted, non-AI-generated look with custom CSS themes (Turquoise & Soft Cream).

## Architecture

```mermaid
graph TD
    A[User Message] --> B(Persona Classifier)
    A --> C(Retrieve Context via ChromaDB)
    B --> D{Adaptive Prompt Generator}
    C --> D
    D --> E[Gemini 2.5 Flash]
    E --> F{Escalation Engine}
    F -- High Confidence --> G[Return Response]
    F -- Low Confidence / Sensitive Topic --> H[Human Handoff JSON]
```

## Setup & Installation

### 1. Requirements
Ensure you have Python 3.11+ installed.

### 2. Install Dependencies
```bash
python -m venv .venv
# Activate your virtual environment
# Windows: .\.venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Environment Variables
You must set your Gemini API key in a `.env` file at the root of the project:
```env
GEMINI_API_KEY="your_actual_gemini_api_key_here"
```

### 4. Running the Application
```bash
streamlit run app.py
```

## Testing Instructions

1. **Ingest Data**: Create a `data/` folder and place test `.txt` or `.md` files inside. Run the app and click "Ingest Knowledge Base" in the sidebar.
2. **Test Personas**:
   - Technical: Ask "What is the REST API rate limit?"
   - Frustrated: Say "This is completely broken and unacceptable!"
   - Executive: Ask "What is the ROI timeline for this feature?"
3. **Test Escalation**: Say "I want a refund immediately." Notice the Escalation Panel trigger a JSON payload.

## Future Improvements

- Add asynchronous batch processing for large PDF ingestion.
- Implement a chat history database (e.g., PostgreSQL) instead of in-memory Streamlit state.
- Add user feedback (thumbs up/down) buttons to track response quality over time.
- Connect the Escalation JSON output to a ticketing system (e.g., Zendesk / Jira).
