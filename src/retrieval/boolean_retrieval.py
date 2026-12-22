
import sys
from pathlib import Path
from collections import defaultdict
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

# Add src directory to Python path
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from data.data_loader import load_fiqa
from data.preprocessing import (
    preprocess_corpus,
    preprocess_queries
)


class BooleanRetrieval:

    def __init__(self, processed_corpus):
        self.corpus = processed_corpus
        self.inverted_index = defaultdict(set)

        self.build_index()

    def build_index(self):
        """
        Build an inverted index.

        Each term points to the document IDs
        in which that term appears.
        """

        print("Building Boolean inverted index...")

        for doc_id, document in self.corpus.items():

            unique_tokens = set(document["tokens"])

            for token in unique_tokens:
                self.inverted_index[token].add(doc_id)

        print("Inverted index created successfully!")
        print("Total unique terms:", len(self.inverted_index))

    def search(self, query, mode="AND"):
        """
        Search documents using Boolean AND or OR.
        """

        mode = mode.upper()

        if mode not in ["AND", "OR"]:
            raise ValueError("Mode must be AND or OR.")

        terms = list(dict.fromkeys(query.lower().split()))

        if not terms:
            return []

        # Find documents containing each term
        postings = [
            self.inverted_index.get(term, set())
            for term in terms
        ]

        if mode == "AND":

            results = postings[0].copy()

            for posting in postings[1:]:
                results.intersection_update(posting)

        else:

            results = set()

            for posting in postings:
                results.update(posting)

        return sorted(results)


if __name__ == "__main__":

    print("Loading FiQA dataset...")

    corpus, queries, qrels = load_fiqa(split="test")

    print("Preprocessing documents and queries...")

    processed_corpus = preprocess_corpus(corpus)
    processed_queries = preprocess_queries(queries)

    boolean_model = BooleanRetrieval(processed_corpus)

    # Select the first test query
    query_id = next(iter(processed_queries))

    query_text = processed_queries[query_id]["cleaned"]

    # Use unique tokens to avoid duplicate search terms
    query_terms = list(
        dict.fromkeys(processed_queries[query_id]["tokens"])
    )

    print("\n========== BOOLEAN RETRIEVAL ==========")

    print("Query ID:", query_id)
    print("Original Query:", query_text)
    print("Search Terms:", query_terms)

    # AND search
    and_results = boolean_model.search(
        " ".join(query_terms),
        mode="AND"
    )

    # OR search
    or_results = boolean_model.search(
        " ".join(query_terms),
        mode="OR"
    )

    print("\n========== AND RESULTS ==========")
    print("Matching documents:", len(and_results))

    print("\n========== OR RESULTS ==========")
    print("Matching documents:", len(or_results))

    print("\n========== TOP 5 OR RESULTS ==========")

    for rank, doc_id in enumerate(or_results[:5], start=1):

        document = processed_corpus[doc_id]

        print(f"\nRank: {rank}")
        print("Document ID:", doc_id)
        print("Text:", document["text"][:250])

    print("\nBoolean retrieval completed successfully!")
