from llama_index.core import Document

from data_prepare import clean_text, split_into_sections
import pandas as pd
import re


def chunk_section(text: str, max_length: int = 300):
    sentences = re.split(r'(?<=[.!?])\s+', text)

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_length:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""
            words = sentence.split()
            temp_chunk = ""

            for word in words:
                if len(temp_chunk) + len(word) < max_length:
                    temp_chunk += (" " if temp_chunk else "") + word
                else:
                    chunks.append(temp_chunk.strip())
                    temp_chunk = word
            
            if temp_chunk:
                chunks.append(temp_chunk.strip())
            
            continue

        if len(current_chunk) + len(sentence) < max_length:
            current_chunk += " " + sentence
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
    
    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks

def build_chunks(sections, max_length: int = 300):
    all_chunks = []

    for section_name, content in sections:
        chunks = chunk_section(content, max_length=max_length)

        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            all_chunks.append({
                "section": section_name,
                "text": chunk
            })

    return all_chunks

def build_dataset_chunks(df: pd.DataFrame, max_length: int = 300):
    dataset_chunks = []
    for _, row in df.iterrows():
        candidate_id = str(row["ID"])
        category = row["Category"]
        raw_text = row["Resume_str"]

        cleaned = clean_text(raw_text)
        sections = split_into_sections(cleaned)
        chunks = build_chunks(sections, max_length=max_length)

        for chunk in chunks:
            dataset_chunks.append({
                "candidate_id": candidate_id,
                "category": category,
                "section": chunk["section"],
                "text": chunk["text"],
            })
    return dataset_chunks

def build_documents(dataset_chunks):
    documents = []
    for idx, chunk in enumerate(dataset_chunks):
        doc = Document(
            text=chunk["text"],
            metadata={
                "candidate_id": chunk["candidate_id"],
                "category": chunk["category"],
                "section": chunk["section"],
            },
            id_=f'{chunk["candidate_id"]}_{chunk["section"]}_{idx}'
        )
        documents.append(doc)
    return documents