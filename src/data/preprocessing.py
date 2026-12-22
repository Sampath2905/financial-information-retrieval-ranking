
import re

try:
    from .data_loader import load_fiqa
    from .data_cleaning import clean_text
except ImportError:
    from data_loader import load_fiqa
    from data_cleaning import clean_text


def tokenize(text):
    """
    Convert cleaned text into lowercase tokens.
    """

    text = clean_text(text)
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def preprocess_corpus(corpus):
    """
    Preprocess all documents while preserving document IDs.
    """

    processed_documents = {}

    for doc_id, document in corpus.items():

        title = clean_text(document.get("title", ""))
        text = clean_text(document.get("text", ""))

        combined_text = f"{title} {text}".strip()

        processed_documents[doc_id] = {
            "title": title,
            "text": text,
            "combined_text": combined_text,
            "tokens": tokenize(combined_text)
        }

    return processed_documents


def preprocess_queries(queries):
    """
    Preprocess all search queries.
    """

    processed_queries = {}

    for query_id, query in queries.items():

        processed_queries[query_id] = {
            "original": query,
            "cleaned": clean_text(query),
            "tokens": tokenize(query)
        }

    return processed_queries


if __name__ == "__main__":

    print("Loading FiQA dataset...")

    corpus, queries, qrels = load_fiqa(split="test")

    print("\nPreprocessing documents...")

    processed_corpus = preprocess_corpus(corpus)

    print("Preprocessing queries...")

    processed_queries = preprocess_queries(queries)

    print("\n========== PREPROCESSING RESULTS ==========")

    print("Original documents:", len(corpus))
    print("Processed documents:", len(processed_corpus))

    print("Original queries:", len(queries))
    print("Processed queries:", len(processed_queries))

    # Display a sample document
    doc_id = next(iter(processed_corpus))

    print("\n========== SAMPLE PROCESSED DOCUMENT ==========")

    print("Document ID:", doc_id)
    print("Title:", processed_corpus[doc_id]["title"])
    print("Text:", processed_corpus[doc_id]["text"][:200])
    print("Tokens:", processed_corpus[doc_id]["tokens"][:20])

    # Display a sample query
    query_id = next(iter(processed_queries))

    print("\n========== SAMPLE PROCESSED QUERY ==========")

    print("Query ID:", query_id)
    print("Original:", processed_queries[query_id]["original"])
    print("Tokens:", processed_queries[query_id]["tokens"])

    print("\nData cleaning and preprocessing completed!")
