try:
    __import__('pysqlite3')
    import sys
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import streamlit as st
import os
import time
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables before importing modules that need them
load_dotenv()

from src.classifier import classify_customer_persona
from src.rag_pipeline import LocalRAGPipeline
from src.generator import generate_adaptive_response
from src.escalator import should_escalate, generate_handoff_json
from src.config import DATA_DIR, ESCALATION_CONFIDENCE_THRESHOLD

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Ops Console | Persona Support",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- PREMIUM CSS INJECTION ---
premium_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap');

    /* CSS Variables strictly enforced to ONLY the 4 requested colors + Sage & Beige */
    :root {
        --color-1: #27374D; /* Darkest Navy */
        --color-2: #526D82; /* Slate Blue */
        --color-3: #9DB2BF; /* Light Slate */
        --color-4: #DDE6ED; /* Icy White */
        --color-sage: #9CB080; /* Lighter Sage Green for Boxes */
        --color-beige: #F5F5DC; /* Warm Beige for Background */
        --color-text: #273338; /* Dark Charcoal Text */

        --bg-main: var(--color-beige);
        --bg-secondary: var(--color-sage);
        --bg-card: var(--color-sage);
        
        --accent-primary: var(--color-2);
        --accent-primary-hover: var(--color-1);
        --accent-secondary: var(--color-2);
        --accent-plum: var(--color-text);
        
        --text-dark: var(--color-text);  /* Dark Charcoal for text INSIDE boxes */
        --text-light: var(--color-text); /* Dark Charcoal for text OUTSIDE boxes */
        --text-muted: var(--color-text); /* Dark Charcoal for muted text */
        --text-subtle: var(--color-1);
        
        --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.2);
        --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.2), 0 2px 4px -1px rgba(0, 0, 0, 0.1);
        --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.2), 0 4px 6px -2px rgba(0, 0, 0, 0.1);
        
        --border-radius: 12px;
        --transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    }

    /* Global Typography & Background */
    html, body {
        font-family: 'Inter', sans-serif;
        color: var(--text-light);
        background-color: var(--bg-main) !important;
    }
    
    /* Safely apply Inter to Streamlit elements without breaking icons */
    .stMarkdown, .stText, .stButton, .stMetric, div[data-testid="stSidebar"] {
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: var(--text-light) !important; /* Use light color for headers against dark bg */
        letter-spacing: -0.02em;
    }

    /* Hide Sidebar & Top header padding */
    [data-testid="collapsedControl"] { display: none; }
    .stApp > header { display: none; }
    .block-container { padding-top: 2rem !important; padding-bottom: 2rem !important; max-width: 1600px !important; }

    /* Custom Cards System */
    .saas-card {
        background: var(--bg-card);
        border-radius: var(--border-radius);
        padding: 1.5rem;
        box-shadow: var(--shadow-sm);
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1rem;
        transition: var(--transition);
    }
    .saas-card:hover {
        box-shadow: var(--shadow-md);
    }

    /* Left Panel: Operations & Widgets */
    .left-panel-title {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--accent-plum);
        font-weight: 700;
        margin-bottom: 1rem;
        margin-top: 1.5rem;
    }
    
    .session-item {
        padding: 0.75rem;
        border-radius: 8px;
        cursor: pointer;
        transition: var(--transition);
        border-left: 2px solid transparent;
        display: flex;
        flex-direction: column;
        gap: 0.25rem;
        margin-bottom: 0.5rem;
    }
    .session-item:hover {
        background: var(--bg-secondary);
        border-left: 2px solid var(--accent-primary);
    }
    .session-title { font-size: 0.85rem; font-weight: 500; color: var(--text-dark); }
    .session-time { font-size: 0.75rem; color: var(--text-muted); }

    /* Center Panel: Chat Interface */
    div[data-testid="column"]:nth-of-type(2) div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--bg-card) !important;
        color: var(--text-dark) !important;
        border-radius: var(--border-radius) !important;
        border: 1px solid var(--color-3) !important;
        box-shadow: var(--shadow-sm) !important;
    }
    div[data-testid="column"]:nth-of-type(2) div[data-testid="stVerticalBlock"] {
        padding: 0.5rem;
    }
    
    .empty-state {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        height: 60vh;
        color: var(--text-dark);
        text-align: center;
        animation: fadeIn 0.5s ease;
    }
    .empty-state-icon { font-size: 3rem; margin-bottom: 1rem; color: var(--text-dark); }
    .empty-state-title { font-size: 1.2rem; font-weight: 600; color: var(--text-dark); margin-bottom: 0.5rem; }
    .empty-state-subtitle { font-size: 0.9rem; max-width: 300px; color: var(--text-dark); }

    /* Message Bubbles */
    .stChatMessage {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0.5rem 2rem !important;
    }
    /* User Message */
    [data-testid="chat-message-user"] > div {
        background-color: var(--bg-secondary) !important;
        border-radius: 18px 18px 2px 18px !important;
        padding: 1rem 1.25rem !important;
        border: 1px solid var(--color-2);
        color: var(--text-dark);
        margin-left: auto;
        max-width: 85%;
        box-shadow: var(--shadow-sm);
    }
    /* Assistant Message */
    [data-testid="chat-message-assistant"] > div {
        background-color: var(--bg-card) !important;
        border-radius: 18px 18px 18px 2px !important;
        padding: 1.25rem 1.5rem !important;
        border: 1px solid var(--color-3);
        color: var(--text-dark);
        margin-right: auto;
        max-width: 90%;
        box-shadow: var(--shadow-sm);
        border-left: 3px solid var(--accent-secondary) !important;
    }
    
    /* Timestamp injection helper */
    .msg-timestamp {
        font-size: 0.7rem;
        color: var(--text-dark);
        margin-top: 0.5rem;
        display: flex;
        justify-content: flex-end;
    }

    /* Right Panel: Insights & Diagnostics */
    
    /* Persona Visualizations */
    .persona-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-bottom: 1rem;
    }
    .persona-expert { background: var(--color-3); color: var(--color-1); border: 1px solid var(--color-2); }
    .persona-frustrated { background: var(--color-2); color: var(--color-4); border: 1px solid var(--color-1); }
    .persona-executive { background: var(--color-1); color: var(--color-4); border: 1px solid var(--color-2); }

    /* Confidence Meter */
    .confidence-wrapper { margin-top: 0.5rem; margin-bottom: 1rem; }
    .confidence-label { display: flex; justify-content: space-between; font-size: 0.75rem; color: var(--text-muted); margin-bottom: 0.3rem; font-weight: 500;}
    .confidence-bar-bg { height: 6px; background: var(--bg-secondary); border-radius: 3px; overflow: hidden; }
    .confidence-bar-fill { height: 100%; background: var(--accent-primary); border-radius: 3px; transition: width 1s cubic-bezier(0.4, 0, 0.2, 1); }

    /* Retrieved Sources Cards */
    .source-card {
        background: var(--bg-secondary);
        color: var(--text-dark);
        border: 1px solid var(--color-2);
        border-left: 3px solid var(--color-1);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        transition: var(--transition);
        cursor: pointer;
    }
    .source-card:hover { border-color: var(--color-1); box-shadow: var(--shadow-sm); transform: translateY(-1px); }
    .source-info { display: flex; flex-direction: column; gap: 0.2rem; }
    .source-name { font-size: 0.85rem; font-weight: 600; color: var(--text-dark); }
    .source-meta { font-size: 0.7rem; color: var(--text-muted); }
    .source-score { font-size: 0.8rem; font-weight: 700; color: var(--color-4); background: var(--color-1); padding: 0.2rem 0.5rem; border-radius: 4px; }

    /* Escalation UI */
    .escalation-alert {
        background: var(--color-3);
        border-left: 3px solid var(--color-1);
        padding: 1rem;
        border-radius: 4px 8px 8px 4px;
        margin-bottom: 1rem;
    }
    .escalation-header { display: flex; align-items: center; gap: 0.5rem; color: var(--color-1); font-weight: 600; margin-bottom: 0.5rem; font-size: 0.9rem;}
    .escalation-item { margin-bottom: 0.5rem; }
    .escalation-label { font-size: 0.7rem; text-transform: uppercase; color: var(--text-muted); font-weight: 600;}
    .escalation-value { font-size: 0.85rem; color: var(--text-dark); }

    /* Button overrides */
    .stButton > button {
        background-color: var(--bg-card);
        color: var(--text-dark) !important;
        border: 1px solid var(--color-2);
        border-radius: 6px;
        font-weight: 500;
        transition: var(--transition);
        box-shadow: var(--shadow-sm);
    }
    .stButton > button p {
        color: var(--text-dark) !important;
    }
    .stButton > button:hover {
        border-color: var(--color-1);
        background-color: var(--color-1);
        color: var(--color-4) !important;
        box-shadow: var(--shadow-md);
    }
    .stButton > button:hover p {
        color: var(--color-4) !important;
    }
    .stButton > button:active {
        transform: scale(0.98);
    }
    
    /* Primary action button */
    .primary-btn > div > .stButton > button {
        background-color: var(--accent-primary);
        color: var(--text-light) !important;
        border: none;
    }
    .primary-btn > div > .stButton > button p {
        color: var(--text-light) !important;
    }
    .primary-btn > div > .stButton > button:hover {
        background-color: var(--accent-primary-hover);
        color: var(--text-light) !important;
    }

    /* Expanders styling */
    .streamlit-expanderHeader {
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        color: var(--text-dark) !important;
        background: transparent !important;
        border: none !important;
    }
    div[data-testid="stExpander"] {
        border: 1px solid var(--color-3) !important;
        border-radius: 8px !important;
        background: var(--bg-card) !important;
        color: var(--text-dark) !important;
        box-shadow: var(--shadow-sm) !important;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(5px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
"""
st.markdown(premium_css, unsafe_allow_html=True)

# --- STATE INITIALIZATION ---
if "rag" not in st.session_state:
    try:
        st.session_state.rag = LocalRAGPipeline()
    except Exception as e:
        st.error(f"Failed to initialize RAG Pipeline. Ensure API key is set. Error: {e}")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "stats" not in st.session_state:
    st.session_state.stats = {
        "escalations": 0,
        "docs_ingested": 0
    }

# --- LAYOUT DEFINITION ---
# 3-Panel Workspace: Left (Ops), Center (Chat), Right (Insights)
col_left, col_center, col_right = st.columns([1.2, 2.5, 1.5], gap="large")

# ==========================================
# LEFT PANEL: Operations & Context
# ==========================================
with col_left:
    st.markdown("<h2>Ops Console</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: var(--text-muted); font-size: 0.85rem; margin-top: -10px; margin-bottom: 2rem;'>Intelligent Support Routing</p>", unsafe_allow_html=True)
    
    # Data Management Widget
    html_str = f"""
<div class='saas-card'>
    <div class='left-panel-title' style='margin-top: 0;'>Knowledge Base Sync</div>
    <p style='font-size: 0.8rem; color: var(--text-muted);'>Currently tracking {st.session_state.stats['docs_ingested']} documents in the vector store.</p>
</div>
"""
    st.markdown(html_str, unsafe_allow_html=True)
    
    st.markdown("<div class='primary-btn'>", unsafe_allow_html=True)
    if st.button("Sync Data Directory", use_container_width=True):
        with st.spinner("Indexing workspace documents..."):
            if os.path.exists(DATA_DIR):
                files_processed = 0
                for filename in os.listdir(DATA_DIR):
                    filepath = os.path.join(DATA_DIR, filename)
                    try:
                        if filename.endswith(".txt") or filename.endswith(".md"):
                            with open(filepath, "r", encoding="utf-8") as f:
                                st.session_state.rag.ingest_document(filename, f.read())
                                files_processed += 1
                        elif filename.endswith(".pdf"):
                            import pypdf
                            reader = pypdf.PdfReader(filepath)
                            text = "".join(page.extract_text() for page in reader.pages)
                            st.session_state.rag.ingest_document(filename, text)
                            files_processed += 1
                    except Exception as e:
                        st.error(f"Error on {filename}: {e}")
                if files_processed > 0:
                    st.session_state.stats['docs_ingested'] += files_processed
                    st.success(f"Successfully indexed {files_processed} files.")
                    time.sleep(2)
                    st.rerun()
                else:
                    st.warning("No supported files found.")
            else:
                st.error("Data directory missing.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Saved Sessions
    st.markdown("<div class='left-panel-title'>Recent Activity</div>", unsafe_allow_html=True)
    
    # We use functional buttons that actually load historical conversations
    if st.button("🗂️ API Rate Limit Troubleshooting\n\nToday, 10:42 AM • Technical Expert", use_container_width=True):
        st.session_state.messages = [
            {"role": "user", "content": "I'm getting a 429 Too Many Requests error. How should I implement request caching or exponential backoff?", "time": "10:42"}
        ]
        st.session_state.pop('last_persona', None)
        st.session_state.pop('last_context', None)
        st.session_state.pop('current_escalation', None)
        st.rerun()
        
    if st.button("🗂️ Billing Issue Escalation\n\nYesterday, 14:15 PM • Frustrated User", use_container_width=True):
        st.session_state.messages = [
            {"role": "user", "content": "Why is my account locked?! Whatever I do it doesn't work! I need a refund immediately!", "time": "14:15"}
        ]
        st.session_state.pop('last_persona', None)
        st.session_state.pop('last_context', None)
        st.session_state.pop('current_escalation', None)
        st.rerun()

    if st.button("🗂️ SLA Contract Inquiry\n\nMon, 09:00 AM • Business Exec", use_container_width=True):
        st.session_state.messages = [
            {"role": "user", "content": "Can you provide an executive summary of our SLA regarding incident response times?", "time": "09:00"}
        ]
        st.session_state.pop('last_persona', None)
        st.session_state.pop('last_context', None)
        st.session_state.pop('current_escalation', None)
        st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Clear Current Session", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.pop('last_persona', None)
        st.session_state.pop('last_context', None)
        st.session_state.pop('current_escalation', None)
        st.session_state.pop('escalation_reason', None)
        st.rerun()


# ==========================================
# CENTER PANEL: Main Conversation
# ==========================================
with col_center:
    st.markdown("<h2>Customer Interaction</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: transparent; font-size: 0.85rem; margin-top: -10px; margin-bottom: 2rem;'>Spacer</p>", unsafe_allow_html=True)
    
    chat_box = st.container(height=550)
    with chat_box:
        if len(st.session_state.messages) == 0:
            st.markdown("""
    <div class="empty-state">
        <div class="empty-state-icon">✧</div>
        <div class="empty-state-title">Waiting for customer inquiry</div>
        <div class="empty-state-subtitle">Incoming support requests will appear here. The system will automatically classify the persona and retrieve relevant context.</div>
    </div>
            """, unsafe_allow_html=True)
            
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                # Add subtle timestamp
                st.markdown(f"<div class='msg-timestamp'>{msg.get('time', datetime.now().strftime('%H:%M'))}</div>", unsafe_allow_html=True)

    if user_input := st.chat_input("Enter customer message to simulate interaction..."):
        current_time = datetime.now().strftime('%H:%M')
        st.session_state.messages.append({"role": "user", "content": user_input, "time": current_time})
        st.rerun()


# ==========================================
# RIGHT PANEL: Diagnostics & Insights
# ==========================================
with col_right:
    st.markdown("<h2>Telemetry</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: transparent; font-size: 0.85rem; margin-top: -10px; margin-bottom: 2rem;'>Spacer</p>", unsafe_allow_html=True)
    
    # Process AI Logic if there's a new user message
    if len(st.session_state.messages) > 0 and st.session_state.messages[-1]["role"] == "user":
        user_input = st.session_state.messages[-1]["content"]
        
        with st.spinner("Synthesizing context..."):
            # 1. Classification
            persona_result = classify_customer_persona(user_input)
            
            # 2. Retrieval
            context = st.session_state.rag.retrieve_context(user_input)
            top_score = context[0]["score"] if context else 0.0
            
            # 3. Escalation Check
            escalation_check = should_escalate(user_input, top_score, ESCALATION_CONFIDENCE_THRESHOLD)
            
            if escalation_check["needs_escalation"]:
                st.session_state.stats["escalations"] += 1
                handoff_json = generate_handoff_json(
                    persona=persona_result["persona"],
                    issue_summary=user_input[:100] + "...",
                    retrieved_sources=[c["source"] for c in context],
                    confidence_score=top_score,
                    recommended_action="Human agent intervention required. " + escalation_check["reason"]
                )
                
                response = (
                    f"It seems I'm not fully equipped to handle this request right now ({escalation_check['reason']}). "
                    "I am escalating this ticket to a human support specialist who will reach out shortly."
                )
                st.session_state.current_escalation = handoff_json
                st.session_state.escalation_reason = escalation_check['reason']
            else:
                st.session_state.current_escalation = None
                response = generate_adaptive_response(user_input, persona_result["persona"], context)
            
            # Save response
            st.session_state.messages.append({"role": "assistant", "content": response, "time": datetime.now().strftime('%H:%M')})
            
            # Store metadata for UI
            st.session_state.last_persona = persona_result
            st.session_state.last_context = context
            st.rerun()

    # --- RENDER RIGHT PANEL STATE ---
    
    # 1. Persona Analysis
    st.markdown("<div class='left-panel-title' style='margin-top: 0;'>Persona Intelligence</div>", unsafe_allow_html=True)
    if "last_persona" in st.session_state:
        p_data = st.session_state.last_persona
        persona_name = p_data['persona']
        conf = p_data['confidence']
        
        # Select style based on persona
        if "Technical" in persona_name:
            icon, css_class = "⚡", "persona-expert"
        elif "Frustrated" in persona_name:
            icon, css_class = "🔥", "persona-frustrated"
        else:
            icon, css_class = "📈", "persona-executive"
            
        persona_html = f"""<div class='saas-card'>
<div class='persona-badge {css_class}'>{icon} {persona_name}</div>
<div class='confidence-wrapper'>
<div class='confidence-label'>
<span>Classification Confidence</span>
<span>{conf * 100:.0f}%</span>
</div>
<div class='confidence-bar-bg'>
<div class='confidence-bar-fill' style='width: {conf * 100}%;'></div>
</div>
</div>
<p style='font-size: 0.8rem; color: var(--text-muted); margin-top: 0.5rem; line-height: 1.4;'>
<strong>Reasoning:</strong> {p_data['reasoning']}
</p>
</div>"""
        st.markdown(persona_html, unsafe_allow_html=True)
    else:
        st.markdown("<div class='saas-card'><p style='color: var(--text-muted); font-size: 0.85rem; text-align: center;'>Awaiting conversation context...</p></div>", unsafe_allow_html=True)
        
    # 2. Knowledge Retrieval
    st.markdown("<div class='left-panel-title'>Knowledge Grounding</div>", unsafe_allow_html=True)
    if "last_context" in st.session_state:
        ctx = st.session_state.last_context
        if ctx:
            for c in ctx:
                score_pct = int(c['score'] * 100)
                source_html = f"""<div class='source-card'>
<div class='source-info'>
<span class='source-name'>📄 {c['source']}</span>
<span class='source-meta'>Vector Search Match</span>
</div>
<div class='source-score'>{score_pct}%</div>
</div>"""
                st.markdown(source_html, unsafe_allow_html=True)
        else:
            st.markdown("<div class='saas-card'><p style='color: var(--text-muted); font-size: 0.85rem; text-align: center;'>No relevant documents retrieved.</p></div>", unsafe_allow_html=True)
    else:
         st.markdown("<div class='saas-card'><p style='color: var(--text-muted); font-size: 0.85rem; text-align: center;'>Vector DB idle.</p></div>", unsafe_allow_html=True)
         
    # 3. Escalation Engine
    st.markdown("<div class='left-panel-title'>Escalation Protocol</div>", unsafe_allow_html=True)
    if st.session_state.get("current_escalation"):
        escalation_html = f"""<div class='saas-card' style='border-color: var(--color-1);'>
<div class='escalation-alert'>
<div class='escalation-header'>🚨 Automated Handoff Triggered</div>
<div style='font-size: 0.8rem; color: var(--text-dark);'>The system determined human intervention is required.</div>
</div>
<div class='escalation-item'>
<div class='escalation-label'>Trigger Reason</div>
<div class='escalation-value'>{st.session_state.escalation_reason}</div>
</div>
<div class='escalation-item'>
<div class='escalation-label'>Recommended Queue</div>
<div class='escalation-value'>Tier 2 Support Team</div>
</div>
</div>"""
        st.markdown(escalation_html, unsafe_allow_html=True)
        
        with st.expander("View Raw JSON Payload"):
            st.json(st.session_state.current_escalation)
    else:
        st.markdown("""<div class='saas-card' style='display: flex; align-items: center; gap: 0.5rem;'>
<div style='width: 8px; height: 8px; border-radius: 50%; background: var(--color-2);'></div>
<span style='font-size: 0.85rem; color: var(--text-dark); font-weight: 500;'>Status: Routing Normal</span>
</div>""", unsafe_allow_html=True)
