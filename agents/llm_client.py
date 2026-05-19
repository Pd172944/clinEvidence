"""Unified async LLM client that routes to Anthropic or OpenAI by model name."""

from __future__ import annotations


def is_openai_model(model: str) -> bool:
    return model.startswith(("gpt-", "o1", "o3", "o4"))


async def chat(
    model: str,
    system: str,
    user: str,
    max_tokens: int = 1024,
) -> str:
    """Send a single system+user turn and return the assistant's text.

    Routes to Anthropic or OpenAI based on model name prefix.
    Raises on API error — callers are responsible for try/except.
    """
    if is_openai_model(model):
        return await _openai_chat(model, system, user, max_tokens)
    return await _anthropic_chat(model, system, user, max_tokens)


async def _anthropic_chat(model: str, system: str, user: str, max_tokens: int) -> str:
    import anthropic
    client = anthropic.AsyncAnthropic()
    msg = await client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return msg.content[0].text if msg.content else ""


async def _openai_chat(model: str, system: str, user: str, max_tokens: int) -> str:
    from openai import AsyncOpenAI
    client = AsyncOpenAI()
    completion = await client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return completion.choices[0].message.content or ""
