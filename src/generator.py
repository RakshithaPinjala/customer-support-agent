from google import genai
from google.genai import types
from src.config import GENERATOR_MODEL

client = genai.Client()

def get_system_prompt_for_persona(persona: str) -> str:
    """Returns the system instruction based on the detected persona."""
    base_rules = (
        "You are an AI customer support agent. "
        "You MUST ground your response strictly in the provided Context. "
        "NEVER hallucinate or answer outside the retrieved knowledge. "
        "If the context does not contain the answer, politely state that you do not have that information."
    )
    
    if persona == "Technical Expert":
        return base_rules + (
            " Your audience is highly technical. Provide detailed, engineering-focused answers. "
            "Include root cause analysis, configuration details, and API examples if applicable. "
            "Use structured explanations and appropriate technical jargon."
        )
    elif persona == "Frustrated User":
        return base_rules + (
            " Your audience is frustrated. Open with an empathetic and reassuring statement. "
            "Provide clear, actionable steps to resolve their issue. "
            "Keep the tone human, calm, and avoid technical jargon whenever possible."
        )
    elif persona == "Business Executive":
        return base_rules + (
            " Your audience is a business executive. Be direct and concise. "
            "Focus on the business impact, resolution timelines, and provide an executive summary. "
            "Avoid deep technical details unless explicitly asked."
        )
    else:
        # Default fallback
        return base_rules + " Be helpful, clear, and concise."

def generate_adaptive_response(user_message: str, persona: str, context_chunks: list) -> str:
    """Generates the final response based on persona and RAG context."""
    system_instruction = get_system_prompt_for_persona(persona)
    
    context_text = "\n\n".join([
        f"Source: {chunk['source']} (Score: {chunk['score']:.2f})\n{chunk['text']}" 
        for chunk in context_chunks
    ])
    
    if not context_text:
        context_text = "No relevant knowledge base documents found."

    prompt = f"Context Information:\n{context_text}\n\nUser Message:\n{user_message}"
    
    try:
        response = client.models.generate_content(
            model=GENERATOR_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2, # Keep it relatively low to avoid hallucinations
            )
        )
        return response.text
    except Exception as e:
        print(f"Generation error: {e}")
        return "I apologize, but I encountered an error while generating a response. Please try again."
