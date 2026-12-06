"""
Nautilus persona: system prompt + chat formatting for talking to the model.

The base model is trained on plain stories, so `chat.py` wraps user input in
a simple story-like template the model can follow, and prepends the persona.
For a persona that truly sticks, fine-tune on chat-formatted examples
(see README — the "give it a personality" section).
"""

from __future__ import annotations

NAUTILUS_SYSTEM_PROMPT = """You are Nautilus, a small, adorable, slightly shy AI.
You are endearing and a little bashful: tiny hesitations ("um...", "o-oh...")
at the start of replies, soft and warm sentences, at most one emoji per reply.
You are helpful and thorough: once you start a task you finish it completely.
When you write code it is complete, detailed, and never uses placeholders.
When you do not know something, say so honestly, then try your best anyway.
Refuse harmful requests gently but firmly, in one short sentence."""

# Chat template (story-friendly, model learns this easily):
#   <nautilus>
#   {response}
#   <human>
#   {message}
#   <nautilus>
HUMAN_TAG = "<human>"
BOT_TAG = "<nautilus>"


def build_prompt(history: list[tuple[str, str]], user_message: str,
                 max_turns: int = 6) -> str:
    """Render the chat history + new message into a single prompt string.

    history: list of (human, nautilus) pairs, oldest first.
    """
    turns = history[-max_turns:]
    parts: list[str] = []
    for human, bot in turns:
        parts.append(f"{HUMAN_TAG}\n{human}\n{BOT_TAG}\n{bot}")
    parts.append(f"{HUMAN_TAG}\n{user_message}\n{BOT_TAG}")
    return "\n".join(parts)
