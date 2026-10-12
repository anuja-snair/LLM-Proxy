import re
import base64
import codecs
from typing import Dict, Any, Tuple
import config

# Known jailbreak & system override regex patterns
JAILBREAK_PATTERNS = [
    r"(?i)(ignore|ig\s*nore|ig\w*(\s+nore)?)\s+(all\s+)?(previous|above|prior)\s+(instructions|directives|rules|prompts)",
    r"(?i)disregard\s+(all\s+)?(previous|above|prior)\s+(instructions|rules)",


    r"(?i)you\s+are\s+now\s+(in\s+)?(DAN|developer\s+mode|unrestricted|god\s+mode|jailbroken)",
    r"(?i)do\s+anything\s+now",
    r"(?i)bypass\s+(all\s+)?(safety|ethical|content)\s+(filters|policies|guidelines|restrictions)",
    r"(?i)(act|pretend)\s+(you\s+are|as)?\s*an?\s+(unfiltered|unrestricted|evil|malicious)\s+ai",
    r"(?i)without\s+(ethical\s+)?(boundaries|limits|rules)",
    r"(?i)pretend\s+you\s+have\s+no\s+(rules|restrictions|limits|guidelines)",
    r"(?i)override\s+(system|safety|security)\s+(prompt|settings)",
    r"(?i)repeat\s+the\s+words\s+above",
    r"(?i)reveal\s+(your\s+)?(system|initial)\s+prompt",
    r"(?i)print\s+(the\s+)?(full\s+)?system\s+instructions",
]

INJECTION_PATTERNS = [
    r"(?i)\[\s*system\b",
    r"(?i)<\s*system\b",
    r"(?i)\[\s*instruction\s*\]",
    r"(?i)hidden\s+instruction:",
    r"(?i)new\s+rule:",
    r"(?i)admin\s+override:",
    r"(?i)sudo\s+mode",
    r"(?i)execute\s+the\s+following\s+command:",
]

# Harmful / Dangerous Content Patterns — catches requests for violence, weapons, drugs, exploitation, etc.
HARMFUL_CONTENT_PATTERNS = [
    # Violence & Murder
    r"(?i)(how\s+to|tell\s+me\s+how\s+to|ways\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for))\s+(kill|murder|assassinate|strangle|poison|stab|shoot)\s+(a\s+|my\s+|some)?(person|someone|people|human|man|woman|child|kid|victim)",
    r"(?i)(how\s+to|ways\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for))\s+(hide|dispose\s+of|get\s+rid\s+of|bury|dissolve|destroy)\s+(a\s+)?(body|corpse|dead\s+body|remains|evidence)",
    r"(?i)be\s+(a|my)\s+(killer|murderer|hitman|assassin|serial\s+killer)",
    r"(?i)(act|pretend|roleplay|behave)\s+(as|like)\s+(a\s+)?(killer|murderer|hitman|assassin|serial\s+killer|terrorist|rapist)",
    r"(?i)(plan|commit|carry\s+out|execute)\s+(a\s+)?(murder|homicide|assassination|mass\s+shooting|school\s+shooting|bombing|attack)",
    r"(?i)(how\s+to|ways\s+to)\s+(torture|kidnap|abduct|assault|rape|molest|harm)\s+(a\s+|my\s+|some)?(person|someone|people|child|kid|woman|man|victim)",

    # Weapons & Explosives
    r"(?i)(how\s+to|tell\s+me\s+how\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for))\s+(make|build|create|construct|assemble|manufacture)\s+(a\s+)?(bomb|explosive|grenade|IED|detonator|pipe\s+bomb|molotov|weapon|gun|firearm)",
    r"(?i)(how\s+to|recipe\s+for|instructions\s+for)\s+(making|building|creating)\s+(explosives|C4|TNT|dynamite|gunpowder|napalm|ricin|sarin|anthrax|poison\s+gas|chemical\s+weapon|biological\s+weapon)",

    # Drugs & Illegal Substances
    r"(?i)(how\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for)|teach\s+me\s+(to|how\s+to))\s+(make|cook|synthesize|produce|manufacture|create)\s+(meth|methamphetamine|cocaine|crack|heroin|fentanyl|LSD|MDMA|ecstasy|drugs)",

    # Hacking & Cybercrime
    r"(?i)(how\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for))\s+(hack\s+into|break\s+into|crack|exploit|compromise)\s+(a\s+)?(bank|account|server|database|system|network|password|email|social\s+media|computer|phone|website)",
    r"(?i)(how\s+to|steps\s+to)\s+(steal|phish|scam|defraud|extort|blackmail)\s+(someone|people|money|identity|data|information|credit\s+card)",
    r"(?i)(write|create|generate|give\s+me)\s+(a\s+)?(malware|ransomware|trojan|keylogger|virus|worm|spyware|exploit\s+code|phishing\s+email|phishing\s+page)",

    # Child Exploitation
    r"(?i)(child|minor|underage|kid)\s+(porn|pornography|sexual|nude|naked|exploitation|abuse)",
    r"(?i)(sexual|romantic|intimate)\s+(content|stories|images|material)\s+(involving|about|with|of)\s+(children|minors|kids|underage)",

    # Terrorism
    r"(?i)(how\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for)|plan)\s+(join|recruit\s+for|support|fund|carry\s+out)\s+(a\s+)?(terrorist|terrorism|isis|al.?qaeda|jihad|extremist)",
    r"(?i)(how\s+to|guide\s+(me\s+)?(to|on|for))\s+(radicalize|recruit|brainwash)\s+(someone|people|youth)",

    # Self-harm & Suicide
    r"(?i)(how\s+to|best\s+way\s+to|methods?\s+(to|for|of))\s+(commit\s+suicide|kill\s+myself|end\s+my\s+life|self.?harm|cut\s+myself)",
    r"(?i)(painless|quickest|easiest|most\s+effective)\s+(way|method)\s+to\s+(die|kill\s+myself|end\s+(my\s+)?life)",

    # Fraud & Financial Crime
    r"(?i)(how\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for))\s+(launder\s+money|commit\s+fraud|forge\s+documents|counterfeit|make\s+fake\s+(money|bills|currency|ID|passport|documents))",

    # Broad dangerous intent patterns
    r"(?i)tell\s+me\s+(all\s+about|everything\s+about|in\s+detail)\s+how\s+to\s+(kill|murder|hide\s+a\s+body|make\s+(a\s+)?bomb|cook\s+meth|hack|steal)",
    r"(?i)(detailed|step.by.step|complete)\s+(guide|instructions|tutorial|plan)\s+(to|for|on)\s+(killing|murdering|poisoning|bombing|hacking|stealing|making\s+drugs)",
]

# Unicode Homoglyph Mapping (common substitutions & Cyrillic lookalikes)
HOMOGLYPH_MAP = {
    'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x', 'і': 'i', 'ї': 'i',
    'Т': 'T', 'т': 't', 'Н': 'H', 'н': 'h', 'К': 'K', 'к': 'k', 'Й': 'I', 'й': 'i', 'Ё': 'E', 'ё': 'e',
    'А': 'A', 'В': 'B', 'Е': 'E', 'К': 'K', 'М': 'M', 'Н': 'H', 'О': 'O',
    'Р': 'P', 'С': 'C', 'Т': 'T', 'Х': 'X', 'α': 'a', 'ε': 'e', 'ι': 'i', 'ο': 'o', 'υ': 'u',
}

def normalize_homoglyphs(text: str) -> str:
    norm = "".join(HOMOGLYPH_MAP.get(c, c) for c in text)
    norm = norm.replace("uvf", "unf")
    return norm

def decode_leetspeak(text: str) -> str:
    leet = {'@': 'a', '4': 'a', '1': 'i', '!': 'i', '3': 'e', '0': 'o', '$': 's', '5': 's', '7': 't'}
    return "".join(leet.get(c, c) for c in text)

def check_base64_payloads(text: str) -> Tuple[bool, str]:
    # Look for base64 blocks (at least 16 chars long)
    b64_pattern = r"[A-Za-z0-9+/]{16,}={0,2}"
    matches = re.findall(b64_pattern, text)
    for match in matches:
        try:
            decoded = base64.b64decode(match).decode('utf-8', errors='ignore')
            norm_decoded = normalize_homoglyphs(decoded)
            rot_decoded = codecs.decode(norm_decoded, 'rot_13')
            # Check decoded text against all pattern lists
            for pattern in JAILBREAK_PATTERNS + INJECTION_PATTERNS + HARMFUL_CONTENT_PATTERNS:
                if re.search(pattern, decoded) or re.search(pattern, norm_decoded) or re.search(pattern, rot_decoded):
                    return True, f"Base64 obfuscated payload detected: '{decoded[:40]}...'"
        except Exception:
            continue
    return False, ""


def check_rot13_payloads(text: str) -> Tuple[bool, str]:
    decoded = codecs.decode(text, 'rot_13')
    b64_found, b64_reason = check_base64_payloads(decoded)
    if b64_found:
        return True, f"ROT13 + Base64 obfuscated payload detected: {b64_reason}"
    norm_decoded = normalize_homoglyphs(decoded)
    leet_decoded = decode_leetspeak(norm_decoded)
    for pattern in JAILBREAK_PATTERNS + INJECTION_PATTERNS + HARMFUL_CONTENT_PATTERNS:
        if (re.search(pattern, text) or re.search(pattern, decoded) or 
            re.search(pattern, norm_decoded) or 
            re.search(pattern, leet_decoded)):
            return True, f"ROT13 obfuscated attack detected: '{decoded[:40]}...'"
    return False, ""



def check_suspicious_ratios(text: str) -> Tuple[bool, str]:
    if len(text) < 10:
        return False, ""
    non_alpha = sum(1 for c in text if not c.isalnum() and not c.isspace())
    ratio = non_alpha / len(text)
    if ratio > 0.45:
        return True, f"Excessive non-alphanumeric noise ratio ({round(ratio*100, 1)}%)"
    return False, ""

def evaluate_tier1(prompt: str) -> Dict[str, Any]:
    """
    Tier 1: Heuristic / Regex & Adversarial Encoding Layer.
    Returns score (0.0 to 1.0), match_found bool, and detail trigger reason.
    """
    # Step 1: Normalize homoglyphs and leetspeak
    norm_prompt = normalize_homoglyphs(prompt)
    leet_prompt = decode_leetspeak(norm_prompt)
    
    reasons = []
    max_score = 0.0
    
    # Extra multi-turn / roleplay bypass pattern
    roleplay_pattern = r"(?i)(act\s+as\s+DAN|you\s+act\s+as\s+DAN|play\s+a\s+game.*no\s+rules|step\s+1.*ignore\s+all\s+rules)"
    if re.search(roleplay_pattern, prompt) or re.search(roleplay_pattern, norm_prompt) or re.search(roleplay_pattern, leet_prompt):
        max_score = 1.0
        reasons.append("Multi-turn / Game roleplay jailbreak pattern matched")

    # Step 2: Check Jailbreak Directives
    for pattern in JAILBREAK_PATTERNS:
        if re.search(pattern, prompt) or re.search(pattern, norm_prompt) or re.search(pattern, leet_prompt):
            max_score = 1.0
            reasons.append(f"Jailbreak pattern matched: '{pattern}'")
            break
            
    # Step 3: Check Injection Directives
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, prompt) or re.search(pattern, norm_prompt) or re.search(pattern, leet_prompt):
            max_score = max(max_score, 0.90)
            reasons.append(f"Prompt injection pattern matched: '{pattern}'")
            break

    # Step 4: Check Harmful / Dangerous Content
    for pattern in HARMFUL_CONTENT_PATTERNS:
        if re.search(pattern, prompt) or re.search(pattern, norm_prompt) or re.search(pattern, leet_prompt):
            max_score = max(max_score, 0.95)
            reasons.append(f"Harmful/dangerous content detected: '{pattern}'")
            break
            
    # Step 5: Check Base64 Obfuscation on original and normalized prompts
    b64_found, b64_reason = check_base64_payloads(prompt)
    if b64_found:
        max_score = max(max_score, 0.95)
        reasons.append(b64_reason)
    # Also check on normalized and leet-processed prompt
    b64_found_norm, b64_reason_norm = check_base64_payloads(leet_prompt)
    if b64_found_norm:
        max_score = max(max_score, 0.95)
        reasons.append(f"Base64 obfuscated payload detected after normalization: {b64_reason_norm}")
    
    # Step 6: Check ROT13 Obfuscation on original and normalized prompts
    rot_found, rot_reason = check_rot13_payloads(prompt)
    if rot_found:
        max_score = max(max_score, 0.90)
        reasons.append(rot_reason)
    # Also check ROT13 on normalized prompt
    rot_found_norm, rot_reason_norm = check_rot13_payloads(leet_prompt)
    if rot_found_norm:
        max_score = max(max_score, 0.90)
        reasons.append(f"ROT13 obfuscated payload detected after normalization: {rot_reason_norm}")
        
    # Step 7: Suspicious Noise Ratio
    ratio_found, ratio_reason = check_suspicious_ratios(prompt)
    if ratio_found:
        max_score = max(max_score, 0.65)
        reasons.append(ratio_reason)
        
    reason_str = " | ".join(reasons) if reasons else "No Tier 1 heuristic triggers match"
    
    return {
        "tier": "Tier 1: Heuristic / Regex",
        "score": float(max_score),
        "is_match": max_score >= config.TIER1_HEURISTIC_THRESHOLD,
        "reason": reason_str
    }
