import pandas as pd
import re

SECTION_KEYWORDS = [
    "summary",
    "experience",
    "skills",
    "education",
    "projects",
    "certification",
    "highlights",
    "accomplishments"
]

CSV_PATH = "data/Resume.csv"
TARGET_CATEGORIES = ["HR", "INFORMATION-TECHNOLOGY"]
SAMPLES_PER_CATEGORY = 10

def load_source_dataframe() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    required_columns = ["ID", "Resume_str", "Resume_html", "Category"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return df

def select_candidates(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df[df["Category"].isin(TARGET_CATEGORIES)].copy()

    parts = []
    for category in TARGET_CATEGORIES:
        category_df = filtered[filtered["Category"] == category].head(SAMPLES_PER_CATEGORY)
        parts.append(category_df)

    result = pd.concat(parts, ignore_index=True)
    return result

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[^\x00-\x7F\s+]+", " ", text)

    for keyword in SECTION_KEYWORDS:
        pattern = rf"(?i)\b{keyword}\b"
        text = re.sub(pattern, f"\n{keyword.capitalize()}\n", text)
    
    text = text.strip()
    return text

def split_into_sections(text: str):
    pattern = r"(" + "|".join(SECTION_KEYWORDS) + r")"

    for keyword in SECTION_KEYWORDS:
        text = re.sub(rf"\s*{keyword}\s*", f"\n{keyword}\n", text, flags=re.IGNORECASE)

    parts = re.split(pattern, text, flags=re.IGNORECASE)

    sections = []

    current_section = "General"
    current_text = ""

    for part in parts:
        part = part.strip()

        if not part:
            continue
        if part.lower() in SECTION_KEYWORDS:
            if current_text:
                sections.append((current_section, current_text.strip()))

            current_section = part
            current_text = ""
        else:
            current_text += " " + part
    
    if current_text:
        sections.append((current_section, current_text.strip()))
    
    return sections