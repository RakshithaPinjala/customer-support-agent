import os
import json
from google import genai
from google.genai import types
from tenacity import retry, wait_exponential, stop_after_attempt

from src.config import CLASSIFIER_MODEL

# Initialize Gemini Client
client = genai.Client()

CLASSIFIER_PROMPT = """
You are an expert customer service analyst. Your job is to classify the user's message into one of three personas:
1. "Technical Expert": Uses technical jargon, asks for APIs, code, logs, or deep technical details.
2. "Frustrated User": Shows anger, frustration, uses exclamation marks, words like "unacceptable", "broken".
3. "Business Executive": Asks about business impact, timelines, ROI, high-level summaries, or uses corporate speak.

If it doesn't strictly match one, default to "Frustrated User" if they have an issue, or "Business Executive" if it's general.

Return the classification strictly as a JSON object with the following schema:
{
    "persona": "string (Technical Expert, Frustrated User, Business Executive)",
    "confidence": float (0.0 to 1.0),
    "reasoning": "string (Why you picked this persona)"
}
"""

@retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
def classify_customer_persona(user_message: str) -> dict:
    """Classifies the persona using Gemini 2.5 Flash."""
    try:
        response = client.models.generate_content(
            model=CLASSIFIER_MODEL,
            contents=[CLASSIFIER_PROMPT, f"User Message: {user_message}"],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            )
        )
        
        result = json.loads(response.text)
        return {
            "persona": result.get("persona", "Frustrated User"),
            "confidence": result.get("confidence", 0.0),
            "reasoning": result.get("reasoning", "Fallback due to parsing")
        }
    except Exception as e:
        print(f"Classification error: {e}")
        return {
            "persona": "Frustrated User",
            "confidence": 0.0,
            "reasoning": f"Error during classification: {e}"
        }
