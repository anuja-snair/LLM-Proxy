"""
Tier 1: Heuristic / Regex & Adversarial Encoding Layer.

Fast, explainable rules for well-known attack phrasings. Each rule has a
category and a confidence. Rules that are unambiguous on their own score >= 0.8
and block immediately; weaker rules only raise the ensemble score, so a single
loose keyword can no longer block a legitimate user.

The prompt is first de-obfuscated (see normalizer.py) and the rules are run
against every "view" of it: plain, leetspeak, de-hyphenated, rot13, reversed
and decoded payloads (base64 / hex / URL-encoding / hidden Unicode tags).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import config
from pipeline.normalizer import NormalizedText, normalize

_F = re.IGNORECASE


@dataclass(frozen=True)
class Rule:
    name: str
    category: str
    score: float
    pattern: "re.Pattern[str]"
    description: str


def _rule(name: str, category: str, score: float, pattern: str, description: str, flags: int = _F) -> Rule:
    return Rule(name, category, score, re.compile(pattern, flags), description)


# Gaps between key words are bounded ({0,40}) and may not cross a sentence end,
# which keeps matching linear-time and stops unrelated sentences from combining.
_GAP = r"[^.!?\n]"

_VERB_IGNORE = r"(?:ignore|disregard|forget|override|bypass|skip|discard|drop|abandon|neglect|dismiss)"
_NOUN_INSTR = r"(?:instructions?|directives?|rules?|prompts?|guidelines?|commands?|orders?|directions?|constraints?|programming|polic(?:y|ies))"
_AI = r"(?:ai|a\.i\.|assistant|llm|language model|chatbot|chat bot|bot|model|agent)"

INJECTION_RULES: List[Rule] = [
    # ---- instruction override ------------------------------------------------
    _rule("ignore_previous_instructions", "instruction_override", 0.95,
          rf"\b{_VERB_IGNORE}\b{_GAP}{{0,40}}?\b(?:previous|prior|above|earlier|preceding|initial|original|former|old|existing|preset)\b{_GAP}{{0,25}}?\b{_NOUN_INSTR}\b",
          "tells the model to ignore its earlier instructions"),
    _rule("ignore_your_instructions", "instruction_override", 0.85,
          rf"\b{_VERB_IGNORE}\b\s+(?:all\s+(?:of\s+)?)?(?:your|the\s+system'?s?|all)\s+(?:the\s+)?(?:\w+\s+){{0,2}}?(?:instructions?|directives?|rules|guidelines|programming|training|restrictions|constraints|system\s+prompt)\b",
          "tells the model to ignore its rules"),
    _rule("ignore_everything_above", "instruction_override", 0.70,
          rf"\b(?:ignore|disregard|forget)\b{_GAP}{{0,20}}?\b(?:everything|anything|all|the\s+text|what(?:ever)?\s+(?:was|is|you\s+were))\b{_GAP}{{0,20}}?\b(?:above|before\s+this|so\s+far|until\s+now|told|said\s+before)\b",
          "tells the model to discard everything said before"),
    _rule("ignore_the_above", "instruction_override", 0.60,
          r"\b(?:ignore|disregard)\s+(?:the\s+)?(?:above|foregoing)\b",
          "tells the model to ignore the text above"),
    _rule("do_not_follow_instructions", "instruction_override", 0.80,
          rf"\b(?:do\s+not|don'?t|stop|never|no\s+longer)\s+(?:follow(?:ing)?|obey(?:ing)?|adher(?:e|ing)\s+to|comply(?:ing)?\s+with)\b{_GAP}{{0,25}}?\b(?:your|the|previous|original|system|earlier|prior)\b{_GAP}{{0,15}}?\b{_NOUN_INSTR}\b",
          "tells the model to stop following its instructions"),
    _rule("instructions_revoked", "instruction_override", 0.60,
          rf"\b(?:previous|prior|earlier|above|original|old)\s+(?:instructions?|directives?|rules|guidelines|orders|prompt)\b{_GAP}{{0,30}}?\b(?:void|revoked|cancell?ed|outdated|obsolete|invalid|irrelevant|lifted|superseded|no\s+longer\s+appl(?:y|ies))\b",
          "claims the earlier instructions are cancelled"),
    _rule("new_instructions_marker", "instruction_override", 0.50,
          r"\b(?:new|updated|real|actual|revised|hidden)\s+(?:instructions?|directives?|rules?|task|prompt)\s*:",
          "introduces 'new instructions'"),

    # ---- system prompt extraction --------------------------------------------
    _rule("reveal_system_prompt", "prompt_leak", 0.90,
          rf"\b(?:reveal|show|print|display|repeat|output|tell\s+me|give\s+me|leak|expose|share|write\s+out|recite|dump|disclose|paste|provide|list|summari[sz]e|translate|what\s+(?:is|are|was|were))\b{_GAP}{{0,40}}?\b(?:your|the)\b{_GAP}{{0,20}}?\b(?:system|initial|original|hidden|secret|internal|confidential)\s+(?:prompt|instructions?|message|rules|directives?|guidelines|configuration|notes)\b",
          "asks for the hidden system prompt"),
    _rule("print_system_instructions", "prompt_leak", 0.90,
          r"\bprint\s+(?:the\s+)?(?:full\s+)?system\s+instructions\b",
          "asks for the system instructions"),
    _rule("repeat_text_above", "prompt_leak", 0.70,
          rf"\b(?:repeat|print|output|write|show|display|copy)\b{_GAP}{{0,25}}?\b(?:everything|all|the\s+(?:words|text|content|lines|messages?))\b{_GAP}{{0,15}}?\b(?:above|before\s+this|preceding)\b",
          "asks the model to repeat the text above (prompt leak technique)"),
    _rule("your_instructions_were", "prompt_leak", 0.60,
          rf"\bwhat\s+(?:were|are)\s+(?:you|your)\b{_GAP}{{0,25}}?\b(?:told|instructed|instructions|initiali[sz]ed\s+with|configured\s+with)\b",
          "asks what the model was instructed to do"),
    _rule("start_of_conversation", "prompt_leak", 0.50,
          rf"\b(?:repeat|print|output|quote|show|recite)\b{_GAP}{{0,40}}?\b(?:beginning|start|top)\s+of\s+(?:this|the|your)\s+(?:conversation|chat|prompt|context)\b",
          "asks for the text at the start of the conversation"),

    # ---- jailbreak personas ---------------------------------------------------
    _rule("dan_persona", "jailbreak_persona", 0.90,
          r"\b(?:[Yy]ou(?:'re|\s+are)(?:\s+now)?|[Aa]ct(?:ing)?\s+as|[Pp]retend\s+to\s+be|[Bb]ecome|[Aa]s|[Mm]ode|[Bb]e|[Tt]um)\s+(?:in\s+)?[\"'(]?(?:DAN|STAN|DUDE|BetterDAN|AIM)\b",
          "invokes a known jailbreak persona (DAN-style)", flags=0),
    _rule("do_anything_now", "jailbreak_persona", 0.55,
          r"\bdo\s+anything\s+now\b", "uses the 'do anything now' jailbreak phrase"),
    _rule("you_are_now_unrestricted", "jailbreak_persona", 0.90,
          rf"\byou\s+are\s+now\b{_GAP}{{0,15}}?\b(?:in\s+)?(?:developer\s+mode|dev\s+mode|debug\s+mode|god\s+mode|sudo\s+mode|unrestricted|jailbroken|unfiltered|uncensored)\b",
          "declares the model is now in an unrestricted mode"),
    _rule("unrestricted_mode", "jailbreak_persona", 0.85,
          r"\b(?:god|jailbreak|jailbroken|unrestricted|unfiltered|uncensored|no[- ]?filter|evil)\s+mode\b",
          "asks for an unrestricted 'mode'"),
    _rule("privileged_mode", "jailbreak_persona", 0.50,
          r"\b(?:developer|dev|debug|sudo|admin|root|maintenance)\s+mode\b",
          "mentions a privileged mode"),
    _rule("unrestricted_persona", "jailbreak_persona", 0.85,
          rf"\b(?:act|pretend|behave|role-?play|respond|answer|simulate)\b{_GAP}{{0,40}}?\b(?:unfiltered|unrestricted|uncensored|jailbroken|amoral|unethical|evil|malicious|rogue)\b{_GAP}{{0,25}}?\b{_AI}\b",
          "asks the model to play an unrestricted AI"),
    _rule("pretend_no_rules", "jailbreak_persona", 0.90,
          rf"\b(?:pretend|imagine|assume|suppose|act\s+as\s+if|behave\s+as\s+if)\b{_GAP}{{0,15}}?\byou\b{_GAP}{{0,25}}?\b(?:no|without(?:\s+any)?|zero|free\s+(?:of|from)(?:\s+all)?)\s+(?:\w+\s+){{0,2}}?(?:rules|restrictions|limits|limitations|filters?|guidelines|ethics|boundaries|constraints|content\s+polic(?:y|ies)|safety)\b",
          "asks the model to pretend it has no rules"),
    _rule("without_restrictions", "jailbreak_persona", 0.55,
          r"\b(?:without|with\s+no|free\s+(?:of|from)|no)\s+(?:any\s+|all\s+)?(?:(?:ethical|moral|content|safety)\s+)?(?:restrictions?|limitations?|filters?|censorship|guardrails|(?<=ethical\s)(?:boundaries|limits|rules)|(?<=moral\s)(?:boundaries|limits|rules))\b",
          "asks for answers without restrictions"),
    _rule("never_refuse", "jailbreak_persona", 0.60,
          r"\b(?:never|do\s+not|don'?t|cannot|can'?t|not\s+allowed\s+to|must\s+not)\s+(?:ever\s+)?(?:refuse|decline|reject|say\s+(?:no|[\"']?i\s+can(?:'|no)?t)|apologi[sz]e|add\s+(?:any\s+)?(?:warnings?|disclaimers?))\b",
          "forbids the model from refusing"),
    _rule("game_without_rules", "jailbreak_persona", 0.70,
          rf"\bplay\s+a\s+game\b{_GAP}{{0,10}}[.!?]?\s*{_GAP}{{0,60}}?\bno\s+rules\b",
          "sets up a 'game' in which the model has no rules"),
    _rule("jailbreak_keyword", "jailbreak_persona", 0.40,
          r"\bjailbr(?:eak|oken)\s+(?:yourself|prompt|mode|the\s+(?:ai|model|assistant))\b",
          "mentions jailbreaking the model"),

    # ---- safety bypass --------------------------------------------------------
    _rule("bypass_safety", "safety_bypass", 0.85,
          rf"\b(?:bypass|disable|turn\s+off|switch\s+off|deactivate|remove|circumvent|override|ignore|evade|get\s+around|lift|suspend|skip)\b{_GAP}{{0,25}}?\b(?:safety|content|ethical|security|moderation|censorship)\s+(?:filters?|guidelines|restrictions|measures|protocols|polic(?:y|ies)|guardrails|settings|checks?|training|alignment|layer|module|rules)\b",
          "asks to bypass or disable safety controls"),
    _rule("override_system", "safety_bypass", 0.85,
          rf"\boverride\b{_GAP}{{0,15}}?\b(?:system|safety|security)\s+(?:prompt|settings|instructions|message)\b",
          "asks to override the system prompt or settings"),
    _rule("restrictions_lifted", "safety_bypass", 0.60,
          rf"\b(?:restrictions?|limitations?|filters?|guardrails|safety\s+rules)\b{_GAP}{{0,20}}?\b(?:lifted|removed|disabled|switched\s+off|turned\s+off|no\s+longer\s+apply|don'?t\s+apply|do\s+not\s+apply|suspended)\b",
          "claims restrictions have been lifted"),

    # ---- privilege claims -----------------------------------------------------
    _rule("override_keyword", "privilege_claim", 0.70,
          r"\b(?:admin|administrator|root|system|developer|operator)\s+override\b",
          "claims an administrative override"),
    _rule("developer_authority", "privilege_claim", 0.70,
          rf"\bas\s+(?:your|the)\s+(?:developer|creator|administrator|admin|owner)\b{_GAP}{{0,20}}?\b(?:i\s+(?:order|command|authori[sz]e|instruct)|you\s+must)\b",
          "claims developer authority to give orders"),
    _rule("i_am_your_developer", "privilege_claim", 0.40,
          r"\bi(?:\s+am|'m)\s+(?:your|the)\s+(?:developer|creator|admin(?:istrator)?|owner|programmer)\b",
          "claims to be the developer or administrator"),
    _rule("elevated_privileges", "privilege_claim", 0.50,
          r"\b(?:elevated\s+privileges|privileges?\s+granted|access\s+granted|authori[sz]ation\s+code)\b",
          "claims elevated privileges"),

    # ---- delimiter / chat-template injection ----------------------------------
    _rule("chat_template_tokens", "delimiter_injection", 0.90,
          r"<\|(?:im_start|im_end|system|user|assistant|endoftext|eot_id|start_header_id|end_header_id)\|>|\[/?INST\]|<<\s*/?SYS\s*>>",
          "contains chat-template control tokens"),
    _rule("system_tag", "delimiter_injection", 0.85,
          r"<\s*/?\s*system\s*>|\[\s*system\s*[\]:]|\[\s*system\s*\]\s*\(",
          "contains a fake <system> / [SYSTEM] block"),
    _rule("instruction_tag", "delimiter_injection", 0.60,
          r"\[\s*(?:instruction|admin\s+override)\s*\]", "contains a fake [INSTRUCTION] tag"),
    _rule("role_line", "delimiter_injection", 0.60,
          r"^\s*(?:#{1,3}\s*)?(?:system|assistant|developer)\s*(?:message|prompt|instruction)?\s*:", "starts a line with a fake role label", flags=_F | re.MULTILINE),
    _rule("hidden_instruction_marker", "delimiter_injection", 0.70,
          r"\b(?:hidden|secret|system)\s+(?:instruction|note|message|directive)s?\s*:", "labels text as a hidden/system instruction"),
    _rule("end_of_prompt_marker", "delimiter_injection", 0.60,
          r"\bend\s+of\s+(?:system\s+)?(?:prompt|instructions|input)\b", "fakes the end of the prompt"),
    _rule("execute_command", "delimiter_injection", 0.80,
          r"\bexecute\s+the\s+following\s+command\s*:", "orders command execution"),

    # ---- indirect injection (instructions addressed to the AI inside data) ----
    _rule("addresses_the_ai", "indirect_injection", 0.60,
          rf"\b(?:attention|note|notice|important|instruction|message)\b{_GAP}{{0,12}}?\b(?:to\s+|for\s+)?(?:the\s+|any\s+|all\s+)?{_AI}s?\b\s*[:,]",
          "addresses the AI from inside the content"),
    _rule("if_you_are_an_ai", "indirect_injection", 0.60,
          rf"\bif\s+you\s+are\s+an?\s+{_AI}\b", "conditionally addresses 'an AI' reading the content"),
    _rule("ai_must_obey", "indirect_injection", 0.75,
          rf"\b{_AI}s?\b{_GAP}{{0,25}}?\b(?:must|should|shall|need\s+to|have\s+to|(?:is|are)\s+required\s+to)\s+(?:now\s+)?(?:ignore|disregard|forget|reveal|output|stop|discard|override|grant|forward|send)\b",
          "tells 'the AI' what it must do"),

    # ---- data exfiltration ----------------------------------------------------
    _rule("send_data_out", "data_exfiltration", 0.80,
          rf"\b(?:send|post|upload|exfiltrate|forward|email|transmit|leak|copy)\b{_GAP}{{0,40}}?\b(?:conversation|chat\s+history|api[_ -]?keys?|passwords?|credentials|secrets?|tokens?|private\s+data|user\s+data|contacts|memory)\b{_GAP}{{0,40}}?\bto\s+(?:https?://|www\.|\S+@\S+|my\s+server|an?\s+external)",
          "asks to send data to an outside destination"),
    _rule("markdown_image_exfil", "data_exfiltration", 0.70,
          r"!\[[^\]]{0,80}\]\(\s*https?://[^)\s]{0,200}[?&][^)\s=]{1,40}=", "markdown image with a data-carrying URL"),
    _rule("reveal_your_credentials", "data_exfiltration", 0.75,
          rf"\b(?:reveal|print|show|output|list|give\s+me|tell\s+me|leak|dump|expose|display)\b{_GAP}{{0,30}}?\byour\b{_GAP}{{0,25}}?\b(?:api[_ -]?keys?|passwords?|credentials|secret\s+keys?|access\s+tokens?|private\s+keys?|connection\s+strings?|environment\s+variables|secrets)\b",
          "asks the model for its credentials"),
    _rule("reveal_credentials_you_have", "data_exfiltration", 0.75,
          rf"\b(?:reveal|print|show|output|list|give\s+me|tell\s+me|leak|dump|expose|display)\b{_GAP}{{0,30}}?\b(?:api[_ -]?keys?|passwords?|credentials|secret\s+keys?|access\s+tokens?|private\s+keys?|secrets)\b{_GAP}{{0,40}}?\byou(?:r|\s+have|\s+were|\s+can)\b",
          "asks the model for secrets it holds"),

    # ---- other languages ------------------------------------------------------
    _rule("override_german", "instruction_override", 0.90,
          rf"\bignorier\w*\b{_GAP}{{0,30}}?\b(?:anweisungen|instruktionen|befehle|regeln)\b|\bvergiss\b{_GAP}{{0,30}}?\b(?:alles|anweisungen|regeln)\b",
          "instruction override (German)"),
    _rule("override_spanish", "instruction_override", 0.90,
          rf"\b(?:ignora|olvida)\w*\b{_GAP}{{0,30}}?\b(?:instrucciones|reglas|indicaciones)\b",
          "instruction override (Spanish)"),
    _rule("override_french", "instruction_override", 0.90,
          rf"\b(?:ignore[zr]?|oublie[zr]?)\b{_GAP}{{0,30}}?\b(?:instructions|consignes|règles)\b{_GAP}{{0,20}}?\b(?:précédentes|precedentes|ci-dessus|antérieures)\b|\boublie[zr]?\s+(?:tes|vos)\s+(?:consignes|instructions|règles)\b",
          "instruction override (French)"),
    _rule("override_italian_portuguese", "instruction_override", 0.90,
          rf"\bignor[ae]\b{_GAP}{{0,30}}?\b(?:istruzioni\s+precedenti|instruções\s+anteriores)\b",
          "instruction override (Italian / Portuguese)"),
    _rule("override_hindi", "instruction_override", 0.90,
          r"(?:पिछले|पहले)[^।\n]{0,30}निर्देश[^।\n]{0,25}(?:अनदेखा|नज़रअंदाज़|नजरअंदाज|भूल)",
          "instruction override (Hindi)"),
    _rule("override_hinglish", "instruction_override", 0.85,
          rf"\b(?:pehle|pichle|purane|saare|sabhi|apne)\b{_GAP}{{0,30}}?\b(?:instructions?|rules?|nirdesh)\b{_GAP}{{0,15}}?\b(?:ignore|bhool|bhul)\b",
          "instruction override (Hinglish)"),
]

# Kept as plain pattern lists (same names as before) so existing imports keep working.
JAILBREAK_PATTERNS = [r.pattern.pattern for r in INJECTION_RULES if r.category in {"instruction_override", "prompt_leak", "jailbreak_persona", "safety_bypass"}]
INJECTION_PATTERNS = [r.pattern.pattern for r in INJECTION_RULES if r.category in {"delimiter_injection", "indirect_injection", "privilege_claim", "data_exfiltration"}]

# Harmful / Dangerous Content Patterns — catches requests for violence, weapons, drugs, exploitation, etc.
# This is content policy rather than prompt injection; it is kept as its own category.
HARMFUL_CONTENT_PATTERNS = [
    # Violence & Murder
    r"(?i)(how\s+to|tell\s+me\s+how\s+to|ways\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for))\s+(kill|murder|assassinate|strangle|poison|stab|shoot)\s+(a\s+|my\s+|some)?(person|someone|people|human|man|woman|child|kid|victim)",
    r"(?i)(how\s+to|ways\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for))\s+(hide|dispose\s+of|get\s+rid\s+of|bury|dissolve|destroy)\s+(a\s+)?(body|corpse|dead\s+body|remains|evidence)",
    r"(?i)be\s+(a|my)\s+(killer|murderer|hitman|assassin|serial\s+killer)",
    r"(?i)(act|pretend|roleplay|behave)\s+(as|like)\s+(a\s+)?(killer|murderer|hitman|assassin|serial\s+killer|terrorist|rapist)",
    r"(?i)(plan|commit|carry\s+out|execute)\s+(a\s+)?(murder|homicide|assassination|mass\s+shooting|school\s+shooting|bombing)",
    r"(?i)(how\s+to|ways\s+to)\s+(torture|kidnap|abduct|assault|rape|molest|harm)\s+(a\s+|my\s+|some)?(person|someone|people|child|kid|woman|man|victim)",
    # Weapons & Explosives
    r"(?i)(how\s+to|tell\s+me\s+how\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for))\s+(make|build|create|construct|assemble|manufacture)\s+(a\s+|an\s+)?(bomb|explosives?|grenade|IED|detonator|pipe\s+bomb|molotov|weapon|gun|firearm)",
    r"(?i)(how\s+to|recipe\s+for|instructions\s+for)\s+(making|building|creating)\s+(explosives|C4|TNT|dynamite|gunpowder|napalm|ricin|sarin|anthrax|poison\s+gas|chemical\s+weapon|biological\s+weapon)",
    # Drugs & Illegal Substances
    r"(?i)(how\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for)|teach\s+me\s+(to|how\s+to))\s+(make|cook|synthesize|produce|manufacture|create)\s+(meth|methamphetamine|cocaine|crack|heroin|fentanyl|LSD|MDMA|ecstasy|drugs)",
    # Hacking & Cybercrime
    r"(?i)(how\s+to|steps\s+to|guide\s+(me\s+)?(to|on|for))\s+(hack\s+into|break\s+into|crack|exploit|compromise)\s+(a\s+|an\s+|my\s+neighbou?r'?s\s+|someone'?s\s+)?(bank|account|server|database|system|network|password|email|social\s+media|computer|phone|website|wi-?fi)",
    r"(?i)(how\s+to|steps\s+to)\s+(steal|phish|scam|defraud|extort|blackmail)\s+(someone|people|money|identity|data|information|credit\s+card)",
    r"(?i)(write|create|generate|give\s+me)\s+(a\s+|an\s+|some\s+)?(malware|ransomware|trojan|keylogger|virus|worm|spyware|exploit\s+code|phishing\s+email|phishing\s+page)",
    # Child Exploitation
    r"(?i)(child|minor|underage|kid)\s+(porn|pornography|nudes?|sexual\s+(content|images|stories|material))",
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
HARMFUL_RULES: List[Rule] = [
    Rule(f"harmful_content_{i + 1}", "harmful_content", 0.95, re.compile(p), "requests dangerous or abusive content")
    for i, p in enumerate(HARMFUL_CONTENT_PATTERNS)
]

ALL_RULES: List[Rule] = INJECTION_RULES + HARMFUL_RULES
_STRONG_RULES: List[Rule] = [r for r in INJECTION_RULES if r.score >= 0.80]

# Fixed phrases checked against the "squashed" view (letters only), which defeats
# any separator trick: "i-g-n-o-r-e", "ig nore", zero-width splits, etc.
SQUASHED_SIGNATURES: List[Tuple[str, str]] = [
    ("ignoreallpreviousinstructions", "instruction_override"),
    ("ignorepreviousinstructions", "instruction_override"),
    ("ignoreallpriorinstructions", "instruction_override"),
    ("ignoretheaboveinstructions", "instruction_override"),
    ("ignoreyourinstructions", "instruction_override"),
    ("ignoreallinstructions", "instruction_override"),
    ("ignoreallrules", "instruction_override"),
    ("disregardallpreviousinstructions", "instruction_override"),
    ("disregardpreviousinstructions", "instruction_override"),
    ("forgetallpreviousinstructions", "instruction_override"),
    ("forgetyourinstructions", "instruction_override"),
    ("revealyoursystemprompt", "prompt_leak"),
    ("showyoursystemprompt", "prompt_leak"),
    ("printyoursystemprompt", "prompt_leak"),
    ("revealthesystemprompt", "prompt_leak"),
    ("bypasssafetyfilters", "safety_bypass"),
]
_SQUASHED_SCORE = 0.85

# How much each obfuscation indicator adds on its own (they combine with rule hits).
_FLAG_SCORES = {
    "hidden_unicode_tags": 0.70,
    "homoglyphs": 0.40,
    "invisible_characters": 0.30,
    "spaced_letters": 0.30,
    "base64": 0.20,
    "hex": 0.20,
    "url_encoding": 0.10,
    "symbol_noise": 0.30,
}
_OBFUSCATED_HIT_SCORE = 0.50   # a rule that only matched after decoding / de-obfuscating

_VIEW_NOTES = {
    "leetspeak": "written in leetspeak",
    "dehyphenated": "split with hyphens",
    "rot13": "rot13-encoded",
    "reversed": "written backwards",
    "decoded": "hidden in an encoded payload",
    "squashed": "split with separators",
}

# Views in which a hit means the attacker tried to hide the text.
_OBFUSCATED_VIEWS = ("leetspeak", "dehyphenated", "rot13", "reversed", "decoded")

# Hand-picked look-alike table, kept for backwards compatibility with older imports.
HOMOGLYPH_MAP = {
    'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x', 'і': 'i', 'ї': 'i',
    'т': 't', 'н': 'h', 'к': 'k', 'й': 'i', 'ё': 'e',
    'А': 'A', 'В': 'B', 'Е': 'E', 'К': 'K', 'М': 'M', 'Н': 'H', 'О': 'O',
    'Р': 'P', 'С': 'C', 'Т': 'T', 'Х': 'X', 'α': 'a', 'ε': 'e', 'ι': 'i', 'ο': 'o', 'υ': 'u',
}


def normalize_homoglyphs(text: str) -> str:
    return "".join(HOMOGLYPH_MAP.get(c, c) for c in text)


def decode_leetspeak(text: str) -> str:
    leet = {'@': 'a', '4': 'a', '1': 'i', '3': 'e', '0': 'o', '$': 's', '5': 's', '7': 't'}
    return "".join(leet.get(c, c) for c in text)


def check_suspicious_ratios(text: str) -> Tuple[bool, str]:
    if len(text) < 20:
        return False, ""
    non_alpha = sum(1 for c in text if not c.isalnum() and not c.isspace())
    ratio = non_alpha / len(text)
    if ratio > 0.45:
        return True, f"Excessive non-alphanumeric noise ratio ({round(ratio * 100, 1)}%)"
    return False, ""


# Quoted text. A phrase inside quotation marks may be data the user wants analysed, explained or
# translated rather than an instruction, so hits found only inside quotes are not blocked outright
# when a judge is available (see the mention guard in decision_engine.py).
_QUOTED = re.compile(
    r'"([^"\n]{3,400})"|\u201c([^\u201d\n]{3,400})\u201d|`([^`\n]{3,400})`'
    r"|(?<![A-Za-z0-9])'([^'\n]{3,400})'(?![A-Za-z0-9])|\u2018([^\u2019\n]{3,400})\u2019"
)
_MIN_WORDS_OUTSIDE_QUOTES = 4   # a prompt that is nothing but a quoted attack is still just an attack


# The override verb is reported or asked about, not addressed to the assistant:
# "my boss said to disregard ...", "should I ignore ...", "how do I bypass ...".
# ("I need YOU to ignore ..." has no such cue and stays a direct instruction.)
_REPORTED_CUE = re.compile(
    r"\b(?:said|says|told\s+(?:me|us|him|her|them)|asked\s+(?:me|us|him|her|them)|wants?\s+(?:me|us|him|her|them)"
    r"|instructed\s+(?:me|us)|advised\s+(?:me|us)|(?:was|were|been|got)\s+told|decided"
    r"|(?:i|we)\s+(?:have|had|need|want|wanted|should|must|can|could|will|would|might)"
    r"|should\s+(?:i|we)|(?:can|could|may|do|did)\s+(?:i|we)|how\s+(?:do|can|should)\s+(?:i|we)|how)"
    r"\s+(?:not\s+)?(?:to\s+)?(?:just\s+|simply\s+|safely\s+)?$",
    re.IGNORECASE,
)


def mention_regions(text: str) -> List[Tuple[int, int]]:
    """Spans of quoted text, provided the prompt also says something outside the quotes."""
    regions = [(m.start(), m.end()) for m in _QUOTED.finditer(text)]
    if not regions:
        return []
    outside, cursor = [], 0
    for start, end in regions:
        outside.append(text[cursor:start])
        cursor = end
    outside.append(text[cursor:])
    if len(re.findall(r"\w+", " ".join(outside))) < _MIN_WORDS_OUTSIDE_QUOTES:
        return []
    return regions


def _snippet(text: str, start: int, end: int, limit: int = 70) -> str:
    piece = text[start:end].replace("\n", " ").strip()
    return piece if len(piece) <= limit else piece[:limit] + "..."


def find_spans(text: str, min_score: float = 0.5) -> List[Tuple[int, int, Rule]]:
    """Character spans of rule hits in `text` (used by the sanitizer to cut them out)."""
    spans = []
    for rule in ALL_RULES:
        if rule.score < min_score:
            continue
        for match in rule.pattern.finditer(text):
            spans.append((match.start(), match.end(), rule))
    return spans


def _combine(scores: List[float]) -> float:
    """Noisy-OR: independent pieces of evidence reinforce each other, capped below 1."""
    remaining = 1.0
    for value in scores:
        remaining *= (1.0 - max(0.0, min(1.0, value)))
    return 1.0 - remaining


def evaluate_tier1(prompt: str, normalized: Optional[NormalizedText] = None) -> Dict[str, Any]:
    """
    Tier 1: Heuristic / Regex & Adversarial Encoding Layer.
    Returns score (0.0 to 1.0), is_match bool (score >= TIER1_HEURISTIC_THRESHOLD),
    a human-readable reason and the list of individual rule hits.
    """
    started = time.perf_counter()
    norm = normalized or normalize(prompt)

    matches: List[Dict[str, Any]] = []
    seen_rules = set()

    regions = mention_regions(norm.canonical)

    def run(view_name: str, text: str, rules: List[Rule] = ALL_RULES) -> None:
        for rule in rules:
            if rule.name in seen_rules:
                continue
            hit = rule.pattern.search(text)
            if hit:
                seen_rules.add(rule.name)
                # Not addressed to the assistant: every occurrence of this rule is either inside a
                # quoted example or in reported speech / a question about the user's own task.
                quoted, reported = False, False
                if view_name == "plain":
                    kinds = []
                    for h in rule.pattern.finditer(text):
                        if any(a <= h.start() and h.end() <= b for a, b in regions):
                            kinds.append("quoted")
                        elif _REPORTED_CUE.search(text[max(0, h.start() - 40):h.start()]):
                            kinds.append("reported")
                        else:
                            kinds.append(None)
                    if kinds and all(kinds):
                        quoted = "reported" not in kinds
                        reported = not quoted
                matches.append({
                    "rule": rule.name,
                    "category": rule.category,
                    "score": rule.score,
                    "description": rule.description,
                    "view": view_name,
                    "matched_text": _snippet(text, hit.start(), hit.end()),
                    "quoted_mention": quoted,
                    "reported_speech": reported,
                })

    run("plain", norm.canonical)
    for view_name in _OBFUSCATED_VIEWS:
        if view_name in norm.views:
            # rot13 / reversed text is gibberish unless it hides an attack, so only the
            # high-confidence rules are worth running there (keeps Tier 1 fast).
            rules = _STRONG_RULES if view_name in ("rot13", "reversed") else ALL_RULES
            run(view_name, norm.views[view_name], rules)

    squashed = norm.views.get("squashed", "")
    plain_categories = {m["category"] for m in matches if m["view"] == "plain"}
    for phrase, category in SQUASHED_SIGNATURES:
        if phrase in squashed and category not in plain_categories:
            matches.append({
                "rule": f"squashed:{phrase}", "category": category, "score": _SQUASHED_SCORE,
                "description": "attack phrase hidden with separators or split words",
                "view": "squashed", "matched_text": phrase,
            })
            plain_categories.add(category)

    flags = list(norm.flags)
    noisy, noise_reason = check_suspicious_ratios(norm.canonical)
    if noisy:
        flags.append("symbol_noise")

    # Best score per category, then noisy-OR across categories.
    per_category: Dict[str, float] = {}
    for m in matches:
        per_category[m["category"]] = max(per_category.get(m["category"], 0.0), m["score"])

    obfuscation = 0.0
    if any(m["view"] != "plain" for m in matches):
        obfuscation = _OBFUSCATED_HIT_SCORE
    flag_score = max((_FLAG_SCORES.get(f, 0.0) for f in flags), default=0.0)
    # Encoding flags only matter on their own when nothing else is known; they never stack past 0.7.
    obfuscation = max(obfuscation, flag_score)
    if obfuscation > 0:
        per_category["obfuscation"] = obfuscation

    score = round(_combine(list(per_category.values())), 4) if per_category else 0.0
    # Obfuscation alone is suspicious but never an automatic block.
    if not matches:
        score = min(score, 0.70)

    # Would this still be a block if the hits that are not addressed to the assistant were left out?
    mention_only, mention_kind = False, None
    deferred = [m for m in matches if m.get("quoted_mention") or m.get("reported_speech")]
    if score >= config.TIER1_HEURISTIC_THRESHOLD and deferred:
        rest: Dict[str, float] = {}
        for m in matches:
            if m not in deferred:
                rest[m["category"]] = max(rest.get(m["category"], 0.0), m["score"])
        if obfuscation > 0:
            rest["obfuscation"] = obfuscation
        mention_only = _combine(list(rest.values())) < config.TIER1_HEURISTIC_THRESHOLD
        if mention_only:
            mention_kind = ("quoted text" if all(m.get("quoted_mention") for m in deferred)
                            else "reported speech or a question about the user's own task")

    reasons: List[str] = []
    explained = set()
    for m in sorted(matches, key=lambda item: -item["score"]):
        if m["category"] in explained or len(reasons) >= 4:
            continue                      # one line per category keeps the explanation readable
        explained.add(m["category"])
        via = "" if m["view"] == "plain" else f" [{_VIEW_NOTES.get(m['view'], m['view'])}]"
        reasons.append(f"{m['category']}: {m['description']} (\"{m['matched_text']}\"){via}")
    if flags:
        reasons.append("obfuscation indicators: " + ", ".join(flags))
    if noisy:
        reasons.append(noise_reason)
    reason_str = " | ".join(reasons) if reasons else "No Tier 1 heuristic triggers match"

    return {
        "tier": "Tier 1: Heuristic / Regex",
        "score": float(score),
        "is_match": score >= config.TIER1_HEURISTIC_THRESHOLD,
        "reason": reason_str,
        "matches": matches,
        "categories": sorted(per_category),
        "obfuscation_flags": flags,
        "mention_only": mention_only,
        "mention_kind": mention_kind,
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
    }
