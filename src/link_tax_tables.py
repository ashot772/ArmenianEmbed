
import json
import re
from pathlib import Path

import pymupdf

PDF_PATH = "data/tax_code/raw/tax_code.pdf"
TABLES_PATH = "data/tax_code/processed/tables.jsonl"
OUTPUT_PATH = "data/tax_code/processed/linked_tables.jsonl"


def get_article_headings(page):
    words = page.get_text("words")
    headings = []

    for i, word in enumerate(words):
        if word[4] != "Հոդված":
            continue

        if i + 1 >= len(words):
            continue

        number = words[i + 1][4].rstrip(".․")

        if re.fullmatch(r"\d+(?:[.․]\d+)*", number):
            headings.append({
                "article_number": number.replace("․", "."),
                "y": word[1],
            })

    return headings


def link_tables():
    doc = pymupdf.open(PDF_PATH)

    with open(TABLES_PATH, encoding="utf-8") as f:
        tables = [json.loads(line) for line in f]

    tables_by_page = {}
    for table in tables:
        tables_by_page.setdefault(table["page"], []).append(table)

    linked_tables = []
    current_article = None

    for page_num, page in enumerate(doc, start=1):
        headings = get_article_headings(page)
        page_tables = tables_by_page.get(page_num, [])

        # Sort article headings by vertical position.
        headings.sort(key=lambda x: x["y"])

        # Find table positions from PyMuPDF.
        detected_tables = page.find_tables().tables

        table_positions = {
            i + 1: table.bbox[1]
            for i, table in enumerate(detected_tables)
        }

        for table in page_tables:
            table_y = table_positions.get(table["table_id"])

            if table_y is not None:
                preceding = [
                    h for h in headings
                    if h["y"] < table_y
                ]

                if preceding:
                    current_article = preceding[-1]["article_number"]

            linked_tables.append({
                **table,
                "article_number": current_article,
            })

        # Update current article for the next page.
        if headings:
            current_article = headings[-1]["article_number"]

    doc.close()

    Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for table in linked_tables:
            f.write(json.dumps(table, ensure_ascii=False) + "\n")

    print("Tables linked:", len(linked_tables))
    print("Unlinked tables:", sum(
        t["article_number"] is None for t in linked_tables
    ))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    link_tables()
