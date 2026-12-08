import streamlit as st

from eval.run_eval import run_evaluation


st.set_page_config(
    page_title="F-1 OPT Evaluation",
    page_icon="📊",
    layout="wide",
)

st.title("F-1 OPT Assistant Evaluation")
st.write(
    "Evaluate the assistant using the verified questions in "
    "data/eval/golden_questions.csv."
)

provider = st.selectbox(
    "LLM provider",
    ["ollama", "hosted"],
)

top_k = st.slider(
    "Number of retrieved sources",
    min_value=1,
    max_value=10,
    value=5,
)

if st.button("Run Evaluation", type="primary"):
    try:
        with st.spinner("Running evaluation..."):
            output = run_evaluation(
                provider=provider,
                top_k=top_k,
            )

        summary = output["summary"]

        st.subheader("Summary")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Questions",
            summary["question_count"],
        )
        col2.metric(
            "Answer rate",
            f"{summary['answer_rate']:.0%}",
        )
        col3.metric(
            "Citation rate",
            f"{summary['citation_rate']:.0%}",
        )
        col4.metric(
            "Disclaimer rate",
            f"{summary['disclaimer_rate']:.0%}",
        )

        st.metric(
            "Average reference-token recall",
            f"{summary['average_reference_token_recall']:.1%}",
        )

        st.subheader("Detailed Results")
        st.dataframe(
            output["records"],
            use_container_width=True,
        )

    except Exception as error:
        st.error("Evaluation could not be completed.")
        st.exception(error)
