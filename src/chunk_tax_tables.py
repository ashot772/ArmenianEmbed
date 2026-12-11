
import json
import re
from pathlib import Path

from transformers import AutoTokenizer


# Configuration
MODEL_NAME = "intfloat/multilingual-e5-base"
TARGET_TOKENS = 180
MAX_TOKENS = 220

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data/tax_code/processed/table_documents.jsonl"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/tax_code/processed/table_chunks.jsonl"
)


def load_jsonl(path):
    records = []

    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}"
                    ) from error

    return records


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def count_tokens(text, tokenizer):
    encoded = tokenizer(
        "passage: " + text,
        add_special_tokens=True,
        truncation=False,
        verbose=False
    )
    return len(encoded["input_ids"])


def split_table_text(text):
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    pipe_indices = [
        i for i, line in enumerate(lines)
        if "|" in line
    ]

    if not pipe_indices:
        return lines, []

    first_pipe = pipe_indices[0]

    # Text before the table header
    prefix = lines[:first_pipe]

    # First pipe-separated line is the column header
    header = lines[first_pipe]

    # Remaining lines are table rows or row continuations
    rows = []

    for line in lines[first_pipe + 1:]:
        if "|" in line:
            rows.append(line)
        elif rows:
            rows[-1] += " " + line
        else:
            header += " " + line

    header_lines = prefix + [header]

    return header_lines, rows




def build_table_chunks(document, tokenizer):
    article_number = str(document["article_number"])
    table_id = document["table_id"]
    page = document["page"]

    header_lines, rows = split_table_text(
        document["text"]
    )

    header = "\n".join(header_lines)

    chunks = []
    current_units = []

    def make_text(units):
        return (
            f"Հոդված {article_number}\n"
            f"Աղյուսակ {table_id}\n"
            f"PDF էջ {page}\n"
            f"{header}\n"
            + "\n".join(units)
        ).strip()

    def token_count(units):
        return count_tokens(make_text(units), tokenizer)

    header_tokens = token_count([])

    if header_tokens >= MAX_TOKENS:
        raise ValueError(
            f"Table header itself exceeds limit: "
            f"Article {article_number}, table {table_id}: "
            f"{header_tokens} tokens"
        )

    def save_current():
        nonlocal current_units

        if not current_units:
            return

        text = make_text(current_units)
        tokens = count_tokens(text, tokenizer)

        if tokens > MAX_TOKENS:
            raise ValueError(
                f"Chunk exceeds limit: "
                f"Article {article_number}, table {table_id}: "
                f"{tokens} tokens"
            )

        chunks.append({
            "document_type": "table",
            "article_number": article_number,
            "table_id": table_id,
            "page": page,
            "chunk_index": len(chunks),
            "text": text,
            "token_count": tokens
        })

        current_units = []

    def split_long_unit(unit):
        # Prefer Armenian letter subparts as split boundaries.
        parts = re.split(
            r"(?<!\S)(?=[ա-ֆ]\.)",
            unit
        )

        parts = [p.strip() for p in parts if p.strip()]

        if len(parts) <= 1:
            parts = [unit]

        result = []

        for part in parts:
            if count_tokens(make_text([part]), tokenizer) <= MAX_TOKENS:
                result.append(part)
                continue

            # Fallback: split long text into word groups.
            words = part.split()
            fragment = ""

            for word in words:
                candidate = f"{fragment} {word}".strip()

                if count_tokens(
                    make_text([candidate]),
                    tokenizer
                ) <= MAX_TOKENS:
                    fragment = candidate
                else:
                    if fragment:
                        result.append(fragment)

                    fragment = word

            if fragment:
                if count_tokens(make_text([fragment]), tokenizer) > MAX_TOKENS:
                    raise ValueError(
                        f"Single word exceeds limit in "
                        f"Article {article_number}, table {table_id}"
                    )
                result.append(fragment)

        return result

    for row in rows:
        pieces = split_long_unit(row)

        for piece in pieces:
            candidate = current_units + [piece]

            if token_count(candidate) <= TARGET_TOKENS:
                current_units.append(piece)
                continue

            if current_units:
                save_current()

            if token_count([piece]) <= MAX_TOKENS:
                current_units = [piece]
            else:
                raise ValueError(
                    f"Piece exceeds limit: "
                    f"Article {article_number}, table {table_id}"
                )

    save_current()

    if not rows:
        text = make_text([])

        chunks.append({
            "document_type": "table",
            "article_number": article_number,
            "table_id": table_id,
            "page": page,
            "chunk_index": 0,
            "text": text,
            "token_count": count_tokens(text, tokenizer)
        })

    return chunks




def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    print("Loading table documents...")
    documents = load_jsonl(INPUT_PATH)

    print("Total table documents:", len(documents))

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    all_chunks = []

    for document in documents:
        chunks = build_table_chunks(
            document,
            tokenizer
        )
        all_chunks.extend(chunks)

    save_jsonl(all_chunks, OUTPUT_PATH)

    token_counts = [
        chunk["token_count"]
        for chunk in all_chunks
    ]

    print("\n" + "=" * 50)
    print("TABLE CHUNKING REPORT")
    print("=" * 50)
    print("Input tables:", len(documents))
    print("Output chunks:", len(all_chunks))

    if token_counts:
        print("Minimum tokens:", min(token_counts))
        print(
            "Average tokens:",
            round(sum(token_counts) / len(token_counts), 1)
        )
        print("Maximum tokens:", max(token_counts))
        print(
            "Chunks over limit:",
            sum(count > MAX_TOKENS for count in token_counts)
        )

    print("Output:", OUTPUT_PATH)
    print("=" * 50)


if __name__ == "__main__":
    main()
