from llama_index.core.tools import FunctionTool

from typing import Annotated

from services import (
    search_candidates,
    get_candidate_details,
    ask_general_question,
)

def search_candidates_tool_fn(
        query: Annotated[str, "Natural language candidate search query."]
) -> str:
    print(f"[TOOL] search_candidates called with query={query!r}")
    results = search_candidates(query, top_k=10, max_candidates=3)

    if not results:
        return "No relevant candidates found."
    output = []

    for item in results:
        output.append(
            f"""
Candidate ID: {item['candidate_id']}
Category: {item['category']}
Score: {item['best_score']:.3f}

Summary:
{item['summary']}
""".strip()
        )

        return "\n\n---\n\n".join(output)
    
def candidate_details_tool_fn(
        candidate_id: Annotated[str, "Exact candidate_id returned by the candidate search tool."]
) -> str:
    print(f"[TOOL] candidate_details called with candidate_id={candidate_id!r}")
    result = get_candidate_details(candidate_id)

    if not result:
        return f"Candidate {candidate_id} not found."
    
    chunks_preview = "\n\n".join(
        f"[{chunk['section']}] {chunk['text'][:250]}"
        for chunk in result["chunks"][:3]
    )

    return f"""
Candidate ID: {result['candidate_id']}
Category: {result['category']}
Relevance score: {result['best_score']:.3f}

Summary:
{result['summary']}
 
 Relevant resume excerpts:
 {chunks_preview}
""".strip()

def general_knowledge_tool_fn(
        question: Annotated[str, "A general question not necessarily related to the candidate dataset."]
) -> str:
    print(f"[TOOL] general_knowledge called with questionk={question!r}")
    return ask_general_question(question)

search_candidate_tool = FunctionTool.from_defaults(
    fn=search_candidates_tool_fn,
    name="search_candidates",
    description="Search the indexed resume database for candidates relevant to a query. Returns a list of relevant candidates with summaries.",
)

candidate_details_tool = FunctionTool.from_defaults(
    fn=candidate_details_tool_fn,
    name="candidate_details",
    description="Get detailed information about a specific candidate by candidate_id."
)

general_knowledge_tool = FunctionTool.from_defaults(
    fn=general_knowledge_tool_fn,
    name="general_knowledge",
    description="Answer general knowledge questions when they are not specifically about the indexed candidates."
)