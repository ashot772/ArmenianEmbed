
import json
import re
from pathlib import Path

from transformers import AutoTokenizer


# ==================================================
# Configuration
# ==================================================

MODEL_NAME = "intfloat/multilingual-e5-base"

TARGET_TOKENS = 180
MAX_TOKENS = 220

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data/tax_code/processed/articles.jsonl"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/tax_code/processed/chunks.jsonl"
)

METADATA_OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/tax_code/processed/article_metadata.jsonl"
)


# ==================================================
# Data loading
# ==================================================

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}"
                ) from error

    return records


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


# ==================================================
# Token counting
# ==================================================

def count_tokens(text, tokenizer):
    encoded = tokenizer(
        "passage: " + text,
        add_special_tokens=True,
        truncation=False,
        verbose=False
    )

    return len(encoded["input_ids"])


# ==================================================
# Article heading and status
# ==================================================

def remove_article_heading(text, article_number, title):
    pattern = (
        r"^\s*(?:⚖\s*)?Հոդված\s*\n?\s*"
        + re.escape(str(article_number))
        + r"[.․]?\s*"
    )

    text = re.sub(pattern, "", text, count=1)

    if title:
        title_pattern = (
            r"^\s*"
            + r"\s+".join(
                re.escape(word)
                for word in title.split()
            )
            + r"\s*"
        )

        text = re.sub(
            title_pattern,
            "",
            text,
            count=1
        )

    return text.strip()


def detect_article_status(text):
    normalized = re.sub(
        r"\s+",
        " ",
        text
    ).lower()

    if re.search(
        r"ուժը\s+կորցրած|ուժը\s+կորցրել\s+է|ճանաչվել\s+է\s+ուժը\s+կորցրած",
        normalized
    ):
        return "repealed"

    if re.search(
        r"ուժի\s+մեջ\s+է\s+մտնում|ուժի\s+մեջ\s+մտնելու",
        normalized
    ) and not re.search(r"\d+\s*թվականի", normalized):
        return "review_required"

    return "active"


# ==================================================
# Parse article into numbered parts
# ==================================================

PART_PATTERN = re.compile(
    r"(?<!\S)(\d+(?:[.․]\d+)?[.․])\s+"
)

POINT_PATTERN = re.compile(
    r"(?<!\S)(\d+)\)\s*"
)


def parse_article_structure(text):
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    matches = list(PART_PATTERN.finditer(text))

    if not matches:
        return text, [{
            "part_number": None,
            "text": text
        }] if text else []

    title = text[:matches[0].start()].strip()
    parts = []

    for index, match in enumerate(matches):
        part_number = (
            match.group(1)
            .replace("․", ".")
            .rstrip(".")
        )

        start = match.end()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        content = text[start:end].strip()

        if not content:
            continue

        if re.fullmatch(
            r"\d+(?:[.․]\d+)?[.․]",
            content
        ):
            continue

        parts.append({
            "part_number": part_number,
            "text": content
        })

    return title, parts


# ==================================================
# Split numbered points
# ==================================================

def split_numbered_points(text):
    matches = list(POINT_PATTERN.finditer(text))

    if not matches:
        return [{
            "point_number": None,
            "text": text.strip()
        }]

    units = []

    preamble = text[:matches[0].start()].strip()

    if preamble:
        units.append({
            "point_number": None,
            "text": preamble
        })

    for index, match in enumerate(matches):
        start = match.end()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        content = text[start:end].strip()

        if content:
            units.append({
                "point_number": match.group(1),
                "text": content
            })

    return units


# ==================================================
# Split oversized text
# ==================================================

def split_oversized_text(text, max_tokens, tokenizer):
    sentences = re.split(
        r"(?<=[։.!?])\s+",
        text.strip()
    )

    result = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        candidate = f"{current} {sentence}".strip()

        if count_tokens(candidate, tokenizer) <= max_tokens:
            current = candidate
            continue

        if current:
            result.append(current)
            current = ""

        if count_tokens(sentence, tokenizer) > max_tokens:
            words = sentence.split()
            fragment = ""

            for word in words:
                candidate = f"{fragment} {word}".strip()

                if count_tokens(candidate, tokenizer) <= max_tokens:
                    fragment = candidate
                else:
                    if fragment:
                        result.append(fragment)

                    fragment = word

            if fragment:
                current = fragment

        else:
            current = sentence

    if current:
        result.append(current)

    return result


# ==================================================
# Build chunks
# ==================================================

def build_chunks(article, title, parts, tokenizer):
    article_number = str(article["article_number"])

    chunks = []
    current_units = []

    def make_chunk_text(units):
        body = "\n".join(units)

        heading = f"Հոդված {article_number}."

        if title:
            heading += f" {title}"

        return f"{heading}\n{body}"

    def save_current():
        nonlocal current_units

        if not current_units:
            return

        chunk_text = make_chunk_text(current_units)

        chunks.append({
            "article_number": article_number,
            "title": title,
            "chunk_index": len(chunks),
            "text": chunk_text,
            "token_count": count_tokens(
                chunk_text,
                tokenizer
            )
        })

        current_units = []

    for part in parts:
        part_number = part["part_number"]

        point_units = split_numbered_points(
            part["text"]
        )

        for point in point_units:
            labels = []

            if part_number is not None:
                labels.append(f"Մաս {part_number}.")

            if point["point_number"] is not None:
                labels.append(
                    f"Կետ {point['point_number']})"
                )

            unit_text = " ".join(
                labels + [point["text"]]
            ).strip()

            candidate_units = current_units + [unit_text]

            candidate_text = make_chunk_text(
                candidate_units
            )

            if count_tokens(
                candidate_text,
                tokenizer
            ) <= TARGET_TOKENS:
                current_units.append(unit_text)
                continue

            save_current()

            candidate_text = make_chunk_text(
                [unit_text]
            )

            if count_tokens(
                candidate_text,
                tokenizer
            ) <= MAX_TOKENS:
                current_units = [unit_text]
                continue

            heading = f"Հոդված {article_number}."

            if title:
                heading += f" {title}"

            available_tokens = (
                MAX_TOKENS
                - count_tokens(heading, tokenizer)
            )

            fragments = split_oversized_text(
                unit_text,
                available_tokens,
                tokenizer
            )

            for fragment in fragments:
                fragment_text = make_chunk_text(
                    [fragment]
                )

                chunks.append({
                    "article_number": article_number,
                    "title": title,
                    "chunk_index": len(chunks),
                    "text": fragment_text,
                    "token_count": count_tokens(
                        fragment_text,
                        tokenizer
                    )
                })

    save_current()

    return chunks


# ==================================================
# Process articles
# ==================================================

def process_articles(articles, tokenizer):
    all_chunks = []
    article_metadata = []

    for article in articles:
        article_number = str(article["article_number"])
        raw_text = article["text"]

        # Use the title extracted by extract_tax_code.py
        title = article.get("title", "").strip()

        if not title:
            raise ValueError(
                f"Missing title for article {article_number}"
            )

        status = detect_article_status(raw_text)

        # Remove article heading and title from body
        clean_text = remove_article_heading(
            raw_text,
            article_number,
            title
        )

        # Parse only the article body
        _, parts = parse_article_structure(clean_text)

        metadata = {
            "article_number": article_number,
            "title": title,
            "status": status,
            "parts_detected": len(parts)
        }

        article_metadata.append(metadata)

        if status == "repealed":
            continue

        if not parts:
            continue

        article_chunks = build_chunks(
            article,
            title,
            parts,
            tokenizer
        )

        all_chunks.extend(article_chunks)

    return all_chunks, article_metadata


# ==================================================
# Validation and report
# ==================================================

def print_report(articles, chunks, metadata):
    status_counts = {
        status: sum(
            item["status"] == status
            for item in metadata
        )
        for status in (
            "active",
            "repealed",
            "review_required"
        )
    }

    chunked_articles = {
        chunk["article_number"]
        for chunk in chunks
    }

    without_chunks = [
        item["article_number"]
        for item in metadata
        if item["article_number"] not in chunked_articles
    ]

    token_counts = [
        chunk["token_count"]
        for chunk in chunks
    ]

    print("\n" + "=" * 50)
    print("TAX CODE CHUNKING REPORT")
    print("=" * 50)

    print("Articles:", len(articles))
    print("Metadata records:", len(metadata))
    print("Chunks:", len(chunks))

    print("\nArticle statuses:")
    for status, count in status_counts.items():
        print(f"  {status}: {count}")

    print("\nArticles without chunks:", len(without_chunks))

    if token_counts:
        print("\nToken statistics:")
        print("  Minimum:", min(token_counts))
        print("  Average:", round(
            sum(token_counts) / len(token_counts), 1
        ))
        print("  Maximum:", max(token_counts))

        over_limit = sum(
            count > MAX_TOKENS
            for count in token_counts
        )

        print("  Chunks over limit:", over_limit)

    print("\nOutput files:")
    print(" ", OUTPUT_PATH)
    print(" ", METADATA_OUTPUT_PATH)

    print("=" * 50)

    if len(metadata) != len(articles):
        raise ValueError(
            "Metadata count does not match article count."
        )

    if any(
        count > MAX_TOKENS
        for count in token_counts
    ):
        raise ValueError(
            "Some chunks exceed MAX_TOKENS."
        )


# ==================================================
# Main
# ==================================================

def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    print("Loading articles...")
    articles = load_jsonl(INPUT_PATH)

    if not articles:
        raise ValueError("No articles found in input file.")

    print("Loading tokenizer:", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("Processing articles...")
    chunks, metadata = process_articles(
        articles,
        tokenizer
    )

    save_jsonl(chunks, OUTPUT_PATH)
    save_jsonl(metadata, METADATA_OUTPUT_PATH)

    print_report(
        articles,
        chunks,
        metadata
    )


if __name__ == "__main__":
    main()
