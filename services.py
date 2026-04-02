from db_helper import load_existing_index, retrieve_chunks
from openai_helper import chat_request
from summary import group_by_candidate, summarize_candidate_raw

def _retrieve_ranked_candidates(
        query: str,
        top_k: int = 10,
        candidate_id: str | None = None,
):
    index = load_existing_index()
    nodes = retrieve_chunks(index, query, top_k=top_k)
    grouped = group_by_candidate(nodes)
    
    ranked_candidates = []

    for current_candidate_id, candidate_nodes in grouped.items():
        if candidate_id is not None and current_candidate_id != candidate_id:
            continue
        best_score = max((getattr(node, "score", 0) or 0) for node in candidate_nodes)
        category = candidate_nodes[0].metadata.get("category", "Unknown")
        ranked_candidates.append({
            "candidate_id": current_candidate_id,
            "category": category,
            "best_score": best_score,
            "candidate_nodes": candidate_nodes,
        })
    
    ranked_candidates.sort(key=lambda item: item["best_score"], reverse=True)
    return ranked_candidates

def search_candidates(query: str, top_k: int = 10, max_candidates: int | None = None):
    ranked_candidates = _retrieve_ranked_candidates(query=query, top_k=top_k)    

    if max_candidates is not None:
        ranked_candidates = ranked_candidates[:max_candidates]

    results = []

    for item in ranked_candidates:
        summary = summarize_candidate_raw(
            item["candidate_id"],
            item["candidate_nodes"],
            query,
        )

        results.append({
            "candidate_id": item["candidate_id"],
            "category": item["category"],
            "summary": summary,
            "best_score": item["best_score"],
        })

    return results

def get_candidate_details(candidate_id: str):
    queries = [
        candidate_id,
        f"candidate_id {candidate_id}",
        f"candidate {candidate_id}"
    ]

    ranked_candidates = []

    for query in queries:
        ranked_candidates = _retrieve_ranked_candidates(
            query=query,
            top_k=20,
            candidate_id=candidate_id,
        )
        if ranked_candidates:
            break

    if not ranked_candidates:
        return None

    item = ranked_candidates[0]
    summary = summarize_candidate_raw(
        item["candidate_id"],
        item["candidate_nodes"],
        f"Candidate details for {candidate_id}",
    )

    return {
        "candidate_id": item["candidate_id"],
        "category": item["category"],
        "summary": summary,
        "best_score": item["best_score"],
        "chunks": [
            {
                "section": node.metadata.get("section", "Unknown"),
                "score": getattr(node, "score", None),
                "text": node.text,
            }
            for node in item["candidate_nodes"]
        ]
    }

def ask_general_question(question: str) -> str:
    system_prompt = """
You are a concise and helpful assistant.
Answer general knowledge questions clearly and briefly.
If the question is unrelated to candidates or resumes, that is fine.
Do not invent facts if you are unsure.
"""
    user_prompt = f"""
Question:
{question}

Answer briefly and clearly.
"""
    return chat_request(system_prompt, user_prompt)