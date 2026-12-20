
import streamlit as st

st.set_page_config(
    page_title="Knowledge Intelligence",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Enterprise Knowledge Intelligence")
st.subheader("RAG-Based Knowledge Q&A System")

st.write(
    "Ask questions about the available technical documentation."
)

question = st.text_input(
    "Enter your question:",
    placeholder="Example: What is a Python variable?"
)

if st.button("Ask Question"):

    if question.strip():

        try:
            with st.spinner("Searching documents and generating answer..."):

                from rag_backend import generate_answer
                result = generate_answer(question.strip())

            st.markdown("### Answer")
            st.markdown(result["answer"])

            if result["sources"]:
                st.markdown("### Sources")

                for source in result["sources"]:
                    st.write(
                        f"📄 {source['source']} | "
                        f"Pages {source['start_page']}-"
                        f"{source['end_page']}"
                    )

        except Exception as e:
            st.error(f"Something went wrong: {e}")

    else:
        st.warning("Please enter a question.")
