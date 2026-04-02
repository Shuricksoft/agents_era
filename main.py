
from chunking import build_dataset_chunks, build_documents
from data_prepare import load_source_dataframe, select_candidates
from db_helper import index_exists, load_existing_index, build_new_index, retrieve_chunks
from services import search_candidates, general_knowledge_tool
from summary import summarize_candidate_raw, group_by_candidate

def smoke_test(index):
    query = "HR with recruitment experience"
    # query = "IT candidate with Python and machine learning"
    # query = "candidate with marketing and administration background"

    nodes = retrieve_chunks(index, query, top_k=5, verbose=True)

    grouped = group_by_candidate(nodes)

    first_candidate_id = next(iter(grouped))
    first_candidate_nodes = grouped[first_candidate_id]

    summary = summarize_candidate_raw(first_candidate_id, first_candidate_nodes, query)

    print("\n=== SINGLE CANDIDATE SUMMARY ===")
    print("Candidate:", first_candidate_id)
    print(summary)

def smoke_test2():
    # results = search_candidates( "HR with recruitment experience", top_k=10, max_candidates=1)

    # for item in results:
    #     print(item["candidate_id"], item["category"], item["best_score"])
    #     print(item["summary"])
    #     print("-" * 40)
    answer = general_knowledge_tool("What is HRIS?")
    print(answer)


if __name__ == "__main__":
    if index_exists():
        index = load_existing_index()
        print("Loaded existing index")
    else:
        df = load_source_dataframe()
        selected = select_candidates(df)

        dataset_chunks = build_dataset_chunks(selected, max_length=300)
        documents = build_documents(dataset_chunks)

        print("Selected resumes:", len(selected))
        print("Total chunks:", len(dataset_chunks))
        print("Total documents:", len(documents))
        print()

        index = build_new_index(documents)
        print("Built new index")

    
    # smoke_test(index)

    # smoke_test2()
    




