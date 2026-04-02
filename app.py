import streamlit as st

from db_helper import index_exists, load_existing_index, retrieve_chunks
from summary import group_by_candidate, summarize_candidate_raw, combine_candidate_nodes

@st.cache_resource
def get_index():
    if not index_exists():
        raise RuntimeError("No existing index found. Build the index first")
    return load_existing_index()

@st.cache_data(show_spinner=False)
def summarize_candidate_cached(candidate_id: str, query: str, combined_text: str) -> str:
    return summarize_candidate_raw(candidate_id, candidate_nodes, query)

st.set_page_config(page_title="Candidate Search", layout="wide")

st.title("Candidate Search")
st.write("Search candidates by resume content")

index = get_index()

query = st.text_input(
    "Enter search query",
    value="HR with recruitment experience"
)

top_k = st.slider("Top K chunks", min_value=3, max_value=15, value=10)

search_clicked = st.button("Search")

if search_clicked and query.strip():
    with st.spinner("Searching candidates..."):
        nodes = retrieve_chunks(index, query, top_k=top_k)
        grouped = group_by_candidate(nodes)

    st.subheader("Results")

    if not grouped:
        st.info("No matching candidates found")
    else:
        for candidate_id, candidate_nodes in grouped.items():
            first_node = candidate_nodes[0]
            category = first_node.metadata.get("category", "Unknown")

            combined_text = combine_candidate_nodes(candidate_nodes)
            with st.spinner(f"Summarizing candidate {candidate_id}..."):
                summary = summarize_candidate_cached(candidate_id, query, combined_text)

            with st.container():
                st.markdown(f"### Candidate {candidate_id}")
                st.write(f"**Category:** {category}")
                st.text(summary)

                with st.expander("Show supporting resume chunks"):
                    for i, node in enumerate(candidate_nodes, start=1):
                        section = node.metadata.get("section", "Unknown")
                        score = getattr(node, "score", None)

                        st.markdown(f"**Chunk {i}**")
                        st.write(f"Section: {section}")
                        st.write(f"Score: {score}")
                        st.write(node.text)
                        st.markdown("---")


