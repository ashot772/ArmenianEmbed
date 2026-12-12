import requests

from retrieval import TaxCodeRetriever


QWEN_API_URL = (
    "https://ashot772--armenian-embed-qwen-generate.us-east.modal.run"
)


def get_definition_phrase(question: str) -> str:
    question = question.lower().strip()

    prefixes = [
        "ով է համարվում",
        "ովքեր են համարվում",
        "ինչ է համարվում",
        "ինչպես է սահմանվում",
        "ով է",
        "ովքեր են",
        "ինչ է",
    ]

    for prefix in prefixes:
        if question.startswith(prefix):
            question = question[len(prefix):].strip()
            break

    question = question.rstrip("՞։?!. ")
    return question



def answer_question(
    retriever: TaxCodeRetriever,
    question: str,
    top_k: int = 5,
) -> dict:

    # 1. Retrieve relevant documents
    candidates = retriever.search(
        query=question,
        top_k=20,
    )

    # 2. Keep active documents only


    active_candidates = [
        item
        for item in candidates
        if item["document"].get("status", "active") == "active"
    ]

    # 3. Rerank exact definitions for definition-style questions
    definition_phrase = get_definition_phrase(question)

    if definition_phrase:
        for item in active_candidates:
            doc_text = item["document"].get("text", "").lower()

            definition_patterns = [
                f"{definition_phrase}՝",
                f"{definition_phrase}:",
            ]

            if any(pattern in doc_text for pattern in definition_patterns):
                item["rerank_score"] = item["score"] + 0.10
            else:
                item["rerank_score"] = item["score"]
    else:
        for item in active_candidates:
            item["rerank_score"] = item["score"]

    active_candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    selected = active_candidates[:top_k]

    # 3. Build context from retrieved text
    context_parts = []
    sources = []
    seen_sources = set()

    for item in selected:
        doc = item["document"]

        article_number = doc.get("article_number")
        title = doc.get("title", "")
        text = doc.get("text", "")
        document_type = doc.get("document_type", "article")

        context_parts.append(
            f"[{document_type.upper()} | "
            f"Հոդված {article_number} | {title}]\n"
            f"{text}"
        )

        source_key = (
            document_type,
            article_number,
            title,
        )

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append({
                "document_type": document_type,
                "article_number": article_number,
                "title": title,
                "score": round(item["score"], 4),
            })

    context = "\n\n---\n\n".join(context_parts)

    # 4. Generate answer with Qwen
    response = requests.post(
        QWEN_API_URL,
        json={
            "question": question,
            "context": context,
        },
        timeout=240,
    )

    response.raise_for_status()

    result = response.json()

    if "answer" not in result:
        raise RuntimeError(f"Unexpected Qwen response: {result}")

    # 5. Return answer and sources
    return {
        "question": question,
        "answer": result["answer"],
        "sources": sources,
        "model": result.get("model"),
    }


if __name__ == "__main__":
    print("Loading ArmenianEmbed retrieval system...")
    retriever = TaxCodeRetriever()

    print("\nArmenianEmbed + Qwen RAG Demo")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Հարց: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        try:
            result = answer_question(retriever, question)

            print("\nՊԱՏԱՍԽԱՆ")
            print(result["answer"])

            print("\nԱՂԲՅՈՒՐՆԵՐ")
            for source in result["sources"]:
                print(
                    f"- Հոդված {source['article_number']}: "
                    f"{source['title']} "
                    f"(score: {source['score']})"
                )

            print("\n" + "=" * 60 + "\n")

        except Exception as error:
            print(f"\nՍխալ: {error}\n")
