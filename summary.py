from collections import defaultdict
import openai_helper as oah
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
    oah.validate_openai_config()

    url = f"{oah.openai_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {oah.openai_api_key}",
        "Content-Type": "application/json",
    }

    SYSTEM_PROMPT = """You summarize candidate resume excerpts.
    Be concise, factual, and do not invent information
    """

    USER_PORMPT_TEMPLATE = """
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
    """.strip()

    payload = {
        "model": "openai.gpt-5-mini",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_PORMPT_TEMPLATE.format(
                    candidate_id=candidate_id,
                    combined_text=combined_text,
                    query=query,
                ),
            },
        ],
        "max_completion_tokens": 250,
        "temperature": 0,
    }

    response = requests.post(url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()

    data = response.json()
    return data["choices"][0]["message"]["content"]