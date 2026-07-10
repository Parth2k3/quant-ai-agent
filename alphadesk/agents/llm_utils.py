"""Robust structured-output helpers for small local models.

Small open-weight models (llama3.1 on Ollama, etc.) frequently fail native
tool/JSON modes, so :func:`llm_json` degrades gracefully:

1. try ``model.with_structured_output(schema)``;
2. fall back to a plain ``invoke`` and extract the first balanced ``{...}``
   JSON block from the reply text;
3. one repair retry that re-prompts with the validation error;
4. return ``None`` so the caller can use its deterministic fallback.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel


def message_text(message: Any) -> str:
    """Extract plain text from a LangChain message (content may be a list)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "\n".join(parts)
    return str(content)


def first_json_block(text: str) -> Optional[str]:
    """Return the first balanced ``{...}`` block in *text* (string-aware)."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start : i + 1]
        start = text.find("{", start + 1)
    return None


def llm_json(model: Any, system: str, user: str, schema: type[BaseModel]) -> BaseModel | None:
    """Ask *model* for a JSON object validated against *schema*.

    Returns a validated ``schema`` instance, or ``None`` if every strategy
    fails (callers must then use their deterministic fallback). Never raises.
    """
    if model is None:
        return None
    try:
        schema_hint = json.dumps(schema.model_json_schema())
    except Exception:
        schema_hint = ""
    sys_text = (
        system
        + "\n\nRespond with exactly ONE JSON object that conforms to this JSON schema"
        + " (no markdown fences, no prose before or after):\n"
        + schema_hint
    )

    # Strategy 1: native structured output.
    try:
        result = model.with_structured_output(schema).invoke(
            [SystemMessage(content=sys_text), HumanMessage(content=user)]
        )
        if isinstance(result, schema):
            return result
        if isinstance(result, dict):
            return schema.model_validate(result)
    except Exception:
        pass

    # Strategy 2: plain generation + balanced-brace extraction, with one
    # repair retry that feeds the validation error back to the model.
    prompt = user
    for _ in range(2):
        try:
            raw = message_text(
                model.invoke([SystemMessage(content=sys_text), HumanMessage(content=prompt)])
            )
        except Exception:
            return None
        try:
            block = first_json_block(raw)
            if block is None:
                raise ValueError("no JSON object found in the reply")
            return schema.model_validate_json(block)
        except Exception as exc:
            prompt = (
                user
                + "\n\nYour previous reply was rejected: "
                + str(exc)[:500]
                + "\nReply again with ONLY one valid JSON object matching the schema."
            )
    return None
