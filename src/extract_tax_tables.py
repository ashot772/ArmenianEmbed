
import json
from pathlib import Path

import pymupdf


PDF_PATH = "data/tax_code/raw/tax_code.pdf"
OUTPUT_PATH = "data/tax_code/processed/tables.jsonl"


def extract_tables():
    doc = pymupdf.open(PDF_PATH)

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_tables = 0

    with output_path.open("w", encoding="utf-8") as f:
        for page_num, page in enumerate(doc, start=1):
            tables = page.find_tables().tables

            for table_num, table in enumerate(tables, start=1):
                record = {
                    "page": page_num,
                    "table_id": table_num,
                    "rows": table.row_count,
                    "columns": table.col_count,
                    "data": table.extract(),
                }

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_tables += 1
    pages_processed = len(doc)
    doc.close()

    print(f"Pages processed: {pages_processed}")
    print(f"Tables extracted: {total_tables}")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    extract_tables()
