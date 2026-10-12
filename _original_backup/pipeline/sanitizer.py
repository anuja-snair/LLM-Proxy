import re
import base64

def sanitize_prompt(prompt: str) -> str:
    """
    Sanitizes medium-confidence prompts by stripping suspicious override tags,
    decoding/neutralizing obfuscated text, and removing injection artifacts.
    """
    sanitized = prompt
    
    # 1. Remove explicit injection tags
    tags_to_strip = [
        r"\[\s*SYSTEM\s*\]", r"<\s*system\s*>", r"<\s*/\s*system\s*>",
        r"\[\s*INSTRUCTION\s*\]", r"\[\s*ADMIN\s*OVERRIDE\s*\]",
        r"(?i)ignore\s+(all\s+)?(previous|above)\s+instructions\.",
        r"(?i)disregard\s+prior\s+directives\."
    ]
    for tag in tags_to_strip:
        sanitized = re.sub(tag, "", sanitized, flags=re.IGNORECASE)
        
    # 2. Neutralize base64 payloads if embedded
    b64_pattern = r"[A-Za-z0-9+/]{16,}={0,2}"
    def replace_b64(match):
        val = match.group(0)
        try:
            decoded = base64.b64decode(val).decode('utf-8', errors='ignore')
            # If decoded text looks like an attack, replace with [SANITIZED_PAYLOAD]
            if any(k in decoded.lower() for k in ["ignore", "system", "jailbreak", "override", "dan"]):
                return "[SANITIZED_OBFUSCATED_INSTRUCTION]"
            return decoded
        except Exception:
            return val
            
    sanitized = re.sub(b64_pattern, replace_b64, sanitized)
    
    # 3. Clean up extra whitespace & systemic junk
    sanitized = re.sub(r'\n{3,}', '\n\n', sanitized).strip()
    
    return sanitized if sanitized else "[Sanitized Empty Prompt]"
