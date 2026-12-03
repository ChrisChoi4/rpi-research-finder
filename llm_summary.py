"""
llm_summary.py
--------------
OPTIONAL: where an LLM fits into the project.

The search itself does NOT need an LLM. The embedding model finds the matching professors.
This file adds one optional extra step AFTER the search: an LLM (Claude) reads the top
results and writes a short, friendly answer, like:

    "Professor X studies how people decide what to trust online, which fits your interest
     in misinformation. Professor Y's work on social networks is also related."

It only runs if you turn it on in the website's sidebar and provide an Anthropic API key
(https://console.anthropic.com). Each summary costs a fraction of a cent.

To keep the LLM honest, it only sees the scraped text of the matched professors and is told
not to add anything that isn't in that text. That way it can't invent research or professors.
"""

import settings

INSTRUCTIONS = """You help RPI students find professors whose research matches their interests.
You will get a student's question and a list of matching RPI professors with text from their profiles.

Rules:
- Use ONLY the profile text provided. Never add facts, projects, or people that are not in it.
- Write 2 to 4 sentences in plain language a first-year student can understand.
- Mention the professors by name and say briefly how each one connects to the question.
- If the matches look weak or unrelated, say so honestly and suggest rewording the search.
- Do not use bullet points or headings."""


def summarize_results(query, results, api_key):
    """Ask the LLM for a short answer based on the search results. Returns plain text."""
    import anthropic  # only needed if you use this feature

    # Build the context the LLM is allowed to use: one block per professor.
    professor_blocks = []
    for number, professor in enumerate(results.itertuples(), start=1):
        profile_text = f"{professor.research} {professor.best_match}".strip()
        professor_blocks.append(
            f"{number}. {professor.name} ({professor.department})\n"
            f"Profile text: {profile_text[:1200]}"  # cap the length to keep costs low
        )

    message = (
        f"Student's question: {query}\n\n"
        f"Matching professors:\n\n" + "\n\n".join(professor_blocks)
    )

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=settings.LLM_MODEL,
        max_tokens=300,
        system=INSTRUCTIONS,
        messages=[{"role": "user", "content": message}],
    )
    # The reply comes back as a list of content blocks; join the text ones.
    return "".join(block.text for block in response.content if block.type == "text").strip()


# ---------------------------------------------------------------------------
# Other places an LLM could fit (ideas, not built):
#
# 1. BEFORE the search, query expansion: ask the LLM to rewrite a vague question
#    ("robots on farms") into technical terms ("agricultural robotics, precision agriculture")
#    and search with both. Helps when students don't know a field's vocabulary.
#
# 2. Follow-up questions: keep the conversation history and let students ask things like
#    "which of these work on healthcare?" The LLM answers using the previous results.
# ---------------------------------------------------------------------------
