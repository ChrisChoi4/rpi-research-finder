"""Step 3: the Streamlit website.

Usage:
    streamlit run step3_website.py
"""

import streamlit as st

import settings
from search_engine import SemanticSearch

st.set_page_config(page_title="RPI Research Finder", page_icon="🔎", layout="centered")

NUMBER_OF_RESULTS = 5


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
    st.stop()


with st.sidebar:
    st.header("Search settings")
    all_departments = sorted(engine.faculty["department"].unique())
    chosen_departments = st.multiselect("Only these departments (optional)", all_departments)

    st.divider()
    st.caption(f"Searching {len(engine.faculty)} professors using `{engine.name}`.")
    if st.button("Clear chat"):
        st.session_state.messages = []


def safe_text(text, max_characters=None):
    """Collapse whitespace, optionally truncate, and escape $ (Streamlit treats it as math)."""
    text = " ".join(str(text).split())
    if max_characters and len(text) > max_characters:
        text = text[:max_characters].rsplit(" ", 1)[0] + "..."
    return text.replace("$", "\\$")


def format_results(results):
    if results.empty:
        return ("I couldn't find any professors for that. Try describing it a different way, "
                "or clear the department filter in the sidebar.")

    lines = ["Here are the professors whose work best matches your search:\n"]
    for number, professor in enumerate(results.itertuples(), start=1):
        lines.append(f"**{number}. [{safe_text(professor.name)}]({professor.profile_url})**  ")
        lines.append(f"{safe_text(professor.department)} · match score {professor.score:.2f}\n")
        if professor.research:
            lines.append(f"*Research:* {safe_text(professor.research, 250)}\n")
        lines.append(f"> {safe_text(professor.best_match, 300)}\n")
    return "\n".join(lines)


st.title("RPI Research Finder")
st.write("Describe a research topic you're curious about, in your own words, "
         "and I'll find RPI professors working on it.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("e.g. machine learning for climate data")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            # -1.0 disables the score cutoff.
            results = engine.search(query, NUMBER_OF_RESULTS, minimum_score=-1.0,
                                    departments=chosen_departments)

        reply = format_results(results)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
