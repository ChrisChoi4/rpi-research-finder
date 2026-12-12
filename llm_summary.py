"""Optional: summarize search results with Claude. Needs an Anthropic API key."""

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
    import anthropic

    professor_blocks = []
    for number, professor in enumerate(results.itertuples(), start=1):
        profile_text = f"{professor.research} {professor.best_match}".strip()
        professor_blocks.append(
            f"{number}. {professor.name} ({professor.department})\n"
            f"Profile text: {profile_text[:1200]}"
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
    return "".join(block.text for block in response.content if block.type == "text").strip()
