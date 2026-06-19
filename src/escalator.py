import json

def should_escalate(user_message: str, top_similarity_score: float, threshold: float) -> dict:
    """
    Evaluates whether the conversation should be escalated based on:
    1. Low similarity score (indicating RAG doesn't have the answer)
    2. Sensitive keywords (billing, refund, legal)
    """
    message_lower = user_message.lower()
    
    escalation_triggers = [
        "billing", "refund", "legal", "lawyer", "sue", 
        "cancel account", "chargeback", "manager"
    ]
    
    triggered_keywords = [kw for kw in escalation_triggers if kw in message_lower]
    
    needs_escalation = False
    reason = ""
    
    if top_similarity_score < threshold:
        needs_escalation = True
        reason = f"Knowledge base similarity score ({top_similarity_score:.2f}) is below threshold ({threshold})."
    elif triggered_keywords:
        needs_escalation = True
        reason = f"Sensitive keywords detected: {', '.join(triggered_keywords)}."
        
    return {
        "needs_escalation": needs_escalation,
        "reason": reason
    }

def generate_handoff_json(persona: str, issue_summary: str, retrieved_sources: list, confidence_score: float, recommended_action: str) -> str:
    """Generates a structured JSON for human handoff."""
    handoff_data = {
        "persona": persona,
        "issue_summary": issue_summary,
        "retrieved_sources": retrieved_sources,
        "confidence_score": confidence_score,
        "recommended_action": recommended_action
    }
    return json.dumps(handoff_data, indent=2)
