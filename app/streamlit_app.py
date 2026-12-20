import streamlit as st

from generation.answer import answer_question
from generation.llm import build_llm
from retrieval.search import HybridSearcher


st.set_page_config(
    page_title="F-1 OPT Rules Assistant",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading retrieval system...")
def load_searcher():
    return HybridSearcher()


@st.cache_resource(show_spinner="Loading language model...")
def load_llm(provider):
    return build_llm(provider)


st.title("F-1 OPT Rules Assistant")

st.write(
    "Ask questions about F-1 Optional Practical Training using "
    "the provided source documents."
)

st.sidebar.header("Settings")

provider = st.sidebar.selectbox(
    "LLM provider",
    ["ollama", "hosted"],
)

top_k = st.sidebar.slider(
    "Number of retrieved sources",
    min_value=1,
    max_value=10,
    value=5,
)

question = st.text_area(
    "Enter your question:",
    placeholder=(
        "How many hours per week may a student work in "
        "pre-completion OPT while school is in session?"
    ),
    height=120,
)

ask_button = st.button(
    "Ask Assistant",
    type="primary",
)

if ask_button:
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        try:
            searcher = load_searcher()
            llm_client = load_llm(provider)

            with st.spinner(
                "Searching documents and generating answer..."
            ):
                result = answer_question(
                    question=question,
                    searcher=searcher,
                    llm_client=llm_client,
                    top_k=top_k,
                )

            st.subheader("Answer")
            st.markdown(result["answer"])

            sources = result.get("results", [])

            best_dense_score = max(
                (
                    source.get("dense_score", 0.0)
                    for source in sources
                ),
                default=0.0,
            )

            best_bm25_score = max(
                (
                    source.get("bm25_score", 0.0)
                    for source in sources
                ),
                default=0.0,
            )

            if best_dense_score > 0.0:
                st.caption(
                    "Retrieval mode: Hybrid "
                    "(dense + BM25) | "
                    f"Best dense score: "
                    f"{best_dense_score:.3f}"
                )
            else:
                st.caption(
                    "Retrieval mode: BM25 | "
                    f"Best BM25 score: "
                    f"{best_bm25_score:.3f}"
                )

            with st.expander("Retrieved sources"):
                for number, source in enumerate(
                    sources,
                    start=1,
                ):
                    metadata = source["metadata"]

                    st.markdown(
                        f"**[{number}] "
                        f"{metadata.get('title', 'Untitled source')}**"
                    )

                    st.write(
                        f"Section: "
                        f"{metadata.get('chunk_section', 'Unknown')}"
                    )

                    st.write(source["text"])
                    st.divider()

        except Exception as error:
            st.error(
                "The assistant could not answer the question."
            )
            st.exception(error)
