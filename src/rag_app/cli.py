from rag_app.rag.pipeline import RAGPipeline


def main() -> None:
    pipeline = RAGPipeline()
    print("Advanced RAG CLI ready. Type 'exit' to quit.\n")

    while True:
        question = input("Ask: ").strip()
        if not question or question.lower() in {"exit", "quit"}:
            break

        res = pipeline.run(question)
        print(
            f"\n[Route: {res.route} | Strategy: {res.strategy or 'N/A'} | "
            f"Sources: {len(res.sources)} | {res.latency_ms} ms]"
        )
        print(f"{res.answer}\n" + "-" * 60)


if __name__ == "__main__":
    main()