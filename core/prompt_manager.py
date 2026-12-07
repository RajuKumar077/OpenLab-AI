"""Prompt templates and conversion of UI state into provider-ready chat messages."""

from dataclasses import dataclass

from core.model_metadata import Message

# Older turns are dropped so long chats stay within a small model's context window.
MAX_HISTORY_MESSAGES = 20


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    system: str
    user: str


TEMPLATES: tuple[PromptTemplate, ...] = (
    PromptTemplate(
        "Concise assistant",
        "You are a precise assistant. Answer in as few words as possible without losing accuracy.",
        "Explain the difference between a process and a thread.",
    ),
    PromptTemplate(
        "Step-by-step reasoner",
        "Think through the problem step by step, then state the final answer on its own line starting with 'Answer:'.",
        "A train travels 180 km in 2.5 hours. At the same speed, how long does it take to travel 300 km?",
    ),
    PromptTemplate(
        "Code reviewer",
        "You are a senior engineer reviewing code. List concrete bugs first, then style issues, then suggested fixes.",
        "Review this function:\n\ndef average(values):\n    return sum(values) / len(values)",
    ),
    PromptTemplate(
        "Summarizer",
        "Summarize the user's text in exactly three bullet points. Do not add information that is not in the text.",
        "Paste the text you want summarized here.",
    ),
    PromptTemplate(
        "JSON extractor",
        "Extract the requested fields and reply with valid JSON only, no commentary.",
        "Extract name, city and date from: 'Priya Sharma will visit Hyderabad on 14 March 2026.'",
    ),
    PromptTemplate(
        "Explain like I'm new",
        "Explain concepts in plain language for a beginner. Use one everyday analogy and define any jargon.",
        "What is quantization in machine learning?",
    ),
)


def template_names() -> list[str]:
    return [template.name for template in TEMPLATES]


def get_template(name: str | None) -> PromptTemplate | None:
    return next((template for template in TEMPLATES if template.name == name), None)


def build_messages(
    system_prompt: str,
    history: list[dict] | None,
    user_prompt: str,
    max_history: int = MAX_HISTORY_MESSAGES,
) -> list[Message]:
    """Assemble [system?] + recent history + the new user message.

    Keeps only plain-text user/assistant turns, which also drops any extra keys
    (such as UI metadata) that providers would reject.
    """
    messages: list[Message] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    turns = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in history or []
        if turn.get("role") in ("user", "assistant")
        and isinstance(turn.get("content"), str)
        and turn["content"].strip()
    ]
    messages.extend(turns[-max_history:])
    messages.append({"role": "user", "content": user_prompt})
    return messages
