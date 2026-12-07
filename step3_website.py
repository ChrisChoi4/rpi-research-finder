"""
step3_website.py
----------------
STEP 3: The website, a chat box where students describe a research interest and get
matching RPI professors back.

How to run (after steps 1 and 2):
    streamlit run step3_website.py

Your browser opens the site automatically (usually at http://localhost:8501).
Stop it with Ctrl + C in the terminal.

Built with Streamlit, which turns a Python script into a web page. Important thing to know:
Streamlit re-runs this whole file from top to bottom every time the user does anything
(types a message, picks a filter). That's why:
    - the search engine is loaded with @st.cache_resource (so it loads only ONCE, not every time)
    - the chat history is kept in st.session_state (which survives the re-runs)
"""

import streamlit as st

import settings
from search_engine import SemanticSearch

st.set_page_config(page_title="RPI Research Finder", page_icon="🔎", layout="centered")

NUMBER_OF_RESULTS = 5  # every search shows exactly this many professors


# ---------------------------------------------------------------------------
# Load the search engine once and reuse it
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the search model...")
def load_search_engine():
    return SemanticSearch(settings.MAIN_MODEL)


try:
    engine = load_search_engine()
except (FileNotFoundError, ValueError) as error:
    st.error(f"The search data isn't ready: {error}")
    st.info("Run these first, in the project folder:\n\n"
            "1. `python step1_scrape_faculty.py`\n"
            "2. `python step2_build_embeddings.py`")
    st.stop()  # don't draw the rest of the page


# ---------------------------------------------------------------------------
# Sidebar: search settings
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Search settings")
    all_departments = sorted(engine.faculty["department"].unique())
    chosen_departments = st.multiselect("Only these departments (optional)", all_departments)

    st.divider()
    st.caption(f"Searching {len(engine.faculty)} professors using `{engine.name}`.")
    if st.button("Clear chat"):
        st.session_state.messages = []


# ---------------------------------------------------------------------------
# Turning search results into a chat message
# ---------------------------------------------------------------------------

def safe_text(text, max_characters=None):
    """Shorten text and make it safe to show. Streamlit reads "$" as the start of a math
    formula, so it's escaped; extra spaces and line breaks are removed."""
    text = " ".join(str(text).split())
    if max_characters and len(text) > max_characters:
        text = text[:max_characters].rsplit(" ", 1)[0] + "..."
    return text.replace("$", "\\$")


def format_results(results):
    """Build the reply as Markdown text: one block per professor."""
    if results.empty:
        return ("I couldn't find any professors for that. Try describing it a different way, "
                "or clear the department filter in the sidebar.")

    lines = ["Here are the professors whose work best matches your search:\n"]
    for number, professor in enumerate(results.itertuples(), start=1):
        lines.append(f"**{number}. [{safe_text(professor.name)}]({professor.profile_url})**  ")
        lines.append(f"{safe_text(professor.department)} · match score {professor.score:.2f}\n")
        if professor.research:
            lines.append(f"*Research:* {safe_text(professor.research, 250)}\n")
        lines.append(f"> {safe_text(professor.best_match, 300)}\n")  # the text that matched best
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The chat
# ---------------------------------------------------------------------------

st.title("RPI Research Finder")
st.write("Describe a research topic you're curious about, in your own words, "
         "and I'll find RPI professors working on it.")

# Start the chat history the first time the page loads.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show every earlier message (Streamlit redraws the page each time, so we redraw the history).
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("e.g. machine learning for climate data")

if query:
    # 1. Show and save the user's message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # 2. Search, then build and show the reply
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            # minimum_score=-1.0 turns off the score cutoff, so the top 5 always show
            # (cosine similarity never goes below -1).
            results = engine.search(query, NUMBER_OF_RESULTS, minimum_score=-1.0,
                                    departments=chosen_departments)

        reply = format_results(results)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
