from collections import defaultdict
from openai_helper import chat_request
import requests

def combine_candidate_nodes(candidate_nodes):
    return "\n\n".join(node.text for node in candidate_nodes if node.text)


def group_by_candidate(nodes):
    candidates = defaultdict(list)

    for node in nodes:
        candidate_id = node.metadata.get("candidate_id")
        candidates[candidate_id].append(node)
    
    return candidates

def summarize_candidate_raw(candidate_id, candidate_nodes, query):
    combined_text = combine_candidate_nodes(candidate_nodes)
    return summarize_candidate_raw_from_text(candidate_id, combined_text, query)

# This should be the default normal way to use LLM, but doesn't work with the engine that was used, so I used a fallback with raw queries
# def create_llm():
#     validate_openai_config()
#     return OpenAI(
#         model="gpt-5-mini",
#         api_key=openai_api_key,
#         api_base=openai_base_url,
#         temperature=0
#     )

def summarize_candidate_raw_from_text(candidate_id, combined_text, query):
   

    system_prompt = """You summarize candidate resume excerpts.
    Be concise, factual, and do not invent information
    """

    user_prompt = """
    Candidate ID: {candidate_id}

    User query:
    {query}

    Summarize this candidate in 4-6 sentences. Focus on:
    - likely profession / role
    - experience level (if visible)
    - strongest skills
    - relevant domain knowledge
    - why this candidate matches the query

    Return the answer in this structure:
    - Role:
    - Experience:
    - Skills:
    - Domain:
    - Match:

    Resume excerpts:
    {combined_text}
    """.strip().format(
                    candidate_id=candidate_id,
                    combined_text=combined_text,
                    query=query,
                )
    return chat_request(system_prompt, user_prompt)

    