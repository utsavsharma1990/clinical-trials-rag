"""
Clinical Trials RAG — Interactive CLI Demo
Run: python demo.py
"""

import os
import sys
from src.rag_pipeline import ClinicalTrialsRAG


def print_header():
    print("\n" + "="*60)
    print("   Clinical Trials RAG Pipeline — Demo")
    print("   github.com/utsavsharma1990/clinical-trials-rag")
    print("="*60 + "\n")


def print_result(result: dict):
    print("\n📋 ANSWER:")
    print("-" * 40)
    print(result["answer"])
    print("\n📄 SOURCES:")
    for source in result["sources"]:
        print(f"  • {source}")
    print("-" * 40 + "\n")


def main():
    print_header()

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  OPENAI_API_KEY not set.")
        print("   Set it with: export OPENAI_API_KEY='your-key-here'")
        print("   Get a key at: https://platform.openai.com/api-keys\n")
        sys.exit(1)

    print("🔄 Initializing RAG pipeline with sample clinical trials data...")
    print("   (This loads 3 sample documents: diabetes trial, NSCLC trial, CV review)\n")

    pipeline = ClinicalTrialsRAG(use_sample_data=True)
    pipeline.ingest()

    print("✅ Pipeline ready!\n")
    print("💡 Try asking questions like:")
    print("   • What was the primary endpoint of the diabetes trial?")
    print("   • What were the adverse events in the lung cancer study?")
    print("   • What is a MACE endpoint?")
    print("   • How did Drug X compare to placebo?")
    print("\nType 'quit' to exit.\n")

    while True:
        try:
            question = input("🔍 Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("\nGoodbye!")
            break

        try:
            result = pipeline.query(question)
            print_result(result)
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()
