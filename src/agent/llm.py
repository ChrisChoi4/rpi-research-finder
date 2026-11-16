"""Optional LLM helpers. Everything here falls back gracefully when no API key is set,
so the pipeline still runs (and can be evaluated) without paying for API calls.
"""

import json

from src import config


def _client():
    if not config.OPENAI_API_KEY:
        return None
    from openai import OpenAI
    return OpenAI(api_key=config.OPENAI_API_KEY)


def _chat(prompt, max_tokens=300):
    client = _client()
    if client is None:
        return None
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def expand_query(query):
    """Add related technical terms so plain-language queries match academic wording.

    Example: "AI that helps doctors" -> also search "clinical decision support",
    "medical imaging", "biomedical informatics".
    """
    prompt = (
        "A student is searching for university research using this query:\n"
        f'"{query}"\n\n'
        "List up to 6 related technical terms or phrases a professor might use to describe "
        "this kind of research. Return only a JSON list of strings."
    )
    try:
        reply = _chat(prompt, max_tokens=120)
        terms = json.loads(reply) if reply else []
        return [t for t in terms if isinstance(t, str)]
    except Exception:
        return []  # bad JSON or API error: just search the original query


def summarize(query, professor, passages):
    """Plain-language summary grounded ONLY in the retrieved passages."""
    context = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
    prompt = (
        f"Using ONLY the passages below, write 2 sentences a first-year undergraduate could "
        f"understand, describing {professor}'s research as it relates to: \"{query}\".\n"
        "If the passages don't support a connection, say so. Do not add facts that are not in the passages.\n\n"
        f"{context}"
    )
    try:
        return _chat(prompt, max_tokens=150)
    except Exception:
        return None
