"""Canonical Olympus + 12-Expert Dodekatheon domain registry.

Users can either use the built-in 12-domain Dodekatheon or define any custom
`(expert_name, domain_key, description)` mapping when training a Pantheon on their own domains.
"""
from __future__ import annotations

# Ordered 12-domain Dodekatheon mapping: (expert_name, dataset_domain, role_description)
DODEKATHEON_SPEC: tuple[tuple[str, str, str], ...] = (
    ("apollo",     "math",             "Mathematics, symbolic algebra, and quantitative reasoning"),
    ("artemis",    "code_algo",        "Algorithms, competitive programming, and Python logic"),
    ("hephaestus", "code_swe",         "Software engineering, systems code, and implementation craft"),
    ("demeter",    "stem_science",     "Physics, chemistry, biology, and natural sciences"),
    ("athena",     "logic_verified",   "Formal logic, strategic deduction, and verified multi-step reasoning"),
    ("hestia",     "tabular_data",     "Tables, spreadsheets, ledgers, and structured data analysis"),
    ("hermes",     "tool_agent",       "Tool calling, function schemas, and agentic execution"),
    ("zeus",       "precise_if",       "Strict instruction following, formatting laws, and constraint adherence"),
    ("dionysus",   "persona_creative", "Persona conditioning, creative writing, and stylistic constraints"),
    ("aphrodite",  "chat_analysis",    "Open-ended dialogue, rhetorical analysis, and conversational nuance"),
    ("hera",       "general_qa",       "General world knowledge, civic/historical Q&A, and explanations"),
    ("poseidon",   "multilingual",     "Cross-lingual reasoning, translation, and multilingual fluency"),
)

DOMAIN_TO_GOD: dict[str, str] = {dom: god for god, dom, _ in DODEKATHEON_SPEC}
GOD_TO_DOMAIN: dict[str, str] = {god: dom for god, dom, _ in DODEKATHEON_SPEC}
DODEKATHEON_GODS: tuple[str, ...] = tuple(god for god, _, _ in DODEKATHEON_SPEC)
DODEKATHEON_DOMAINS: tuple[str, ...] = tuple(dom for _, dom, _ in DODEKATHEON_SPEC)
