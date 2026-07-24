import re
from typing import Dict, Any, Tuple

class RAGGuardrails:
    # Basic patterns for prompt injection / jailbreak attempts
    INJECTION_PATTERNS = [
        r"ignore previous instructions",
        r"system prompt",
        r"you are now an unrestricted ai",
        r"dan mode",
        r"bypass rules"
    ]

    @classmethod
    def validate_input(cls, user_query: str) -> Tuple[bool, str]:
        """
        Validates user input against safety guidelines and injection patterns.
        """
        query_lower = user_query.lower()
        
        # 1. Check length sanity
        if len(user_query.strip()) < 3:
            return False, "Query is too short."
            
        # 2. Check for jailbreak / prompt injection patterns
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, query_lower):
                return False, "Potential prompt injection detected."

        return True, "Valid input"

    @classmethod
    def validate_output(cls, answer: str) -> Dict[str, Any]:
        """
        Checks output quality and flags context unanswerability.
        """
        is_fallback = "cannot answer this based on the provided context" in answer.lower()
        
        return {
            "is_valid": True,
            "is_fallback": is_fallback,
            "char_count": len(answer)
        }