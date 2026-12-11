
import pymupdf
import re
import json
from pathlib import Path

PDF_PATH = "data/tax_code/raw/tax_code.pdf"
OUTPUT_PATH = "data/tax_code/processed/articles.jsonl"


# ============================================================
# LOAD PDF
# ============================================================

doc = pymupdf.open(PDF_PATH)

full_text = "\n".join(
    page.get_text("text") for page in doc
)


# ============================================================
# NORMALIZE TEXT
# ============================================================

full_text = full_text.replace("\u00ad", "")
full_text = re.sub(r"[ \t]+", " ", full_text)


# ============================================================
# FIND ARTICLE HEADERS
# Supports:
# ⚖Հոդված 101.
# Հոդված 101.
# ⚖Հոդված
# 105.
# Շահութահարկով հարկման բազան
# ============================================================

pattern = re.compile(
    r"(?m)^\s*(?:⚖\s*)?Հոդված\s*\n?\s*"
    r"(\d+(?:[.․]\d+)*)[.․]?(?=\s|$)"
)

matches = list(pattern.finditer(full_text))


# ============================================================
# EXTRACT ARTICLES AND TITLES
# ============================================================

articles = []

for i, match in enumerate(matches):

    start = match.start()
    end = (
        matches[i + 1].start()
        if i + 1 < len(matches)
        else len(full_text)
    )

    raw_article_text = full_text[start:end]

    leading_trim = len(raw_article_text) - len(raw_article_text.lstrip())

    article_text = raw_article_text.strip()
    article_number = match.group(1).replace("․", ".")

    relative_match_end = match.end() - start - leading_trim

    # Extract title from article header
    header = article_text[relative_match_end:]
    header_lines = [
        line.strip()
        for line in header.splitlines()
        if line.strip()
    ]

    title = ""

    if header_lines:

        first_line = header_lines[0]

        # Case 1: Article number and title are on the same line
        first_line = re.sub(
            rf"^{re.escape(article_number)}[.․]?\s*",
            "",
            first_line
        ).strip()

        if first_line:
            title = first_line

        # Case 2: Article number and title are on separate lines
        elif len(header_lines) > 1:
            title = header_lines[1]

    articles.append({
        "article_number": article_number,
        "title": title,
        "text": article_text
    })


# ============================================================
# VALIDATE DUPLICATE ARTICLE NUMBERS
# ============================================================

article_numbers = [
    article["article_number"]
    for article in articles
]

duplicates = sorted({
    number
    for number in article_numbers
    if article_numbers.count(number) > 1
})


# ============================================================
# SAVE JSONL
# ============================================================

Path(OUTPUT_PATH).parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    for article in articles:
        f.write(
            json.dumps(article, ensure_ascii=False) + "\n"
        )


# ============================================================
# REPORT
# ============================================================

print("=" * 60)
print("TAX CODE EXTRACTION REPORT")
print("=" * 60)

print("Pages:", len(doc))
print("Articles:", len(articles))
print("Unique article numbers:", len(set(article_numbers)))
print("Duplicate article numbers:", duplicates)

missing_titles = [
    article["article_number"]
    for article in articles
    if not article["title"]
]

print("Missing titles:", len(missing_titles))
print("Missing title article numbers:", missing_titles[:30])

print("Output:", OUTPUT_PATH)


# ============================================================
# CHECK FIRST 5 ARTICLES
# ============================================================

print("\nFIRST 5 ARTICLES")

for article in articles[:5]:
    print(
        "\nArticle:",
        article["article_number"],
        "| Title:",
        article["title"]
    )
    print(article["text"][:250])


# ============================================================
# CHECK ARTICLES 101–106
# ============================================================

print("\nARTICLES 101–106")

for article in articles:

    if article["article_number"] in {
        "101", "102", "103", "104", "105", "106"
    }:

        print(
            article["article_number"],
            "|",
            article["title"],
            "|",
            len(article["text"]),
            "characters"
        )
