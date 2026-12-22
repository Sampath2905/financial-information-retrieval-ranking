
from pathlib import Path
from beir.datasets.data_loader import GenericDataLoader


def load_fiqa(split="test"):
    """
    Load the FiQA dataset using the BEIR data loader.

    Available splits: train, dev, test
    """

    project_root = Path(__file__).resolve().parents[2]
    dataset_path = project_root / "dataset" / "raw" / "fiqa"

    if split not in ["train", "dev", "test"]:
        raise ValueError("Split must be train, dev, or test.")

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"FiQA dataset not found: {dataset_path}"
        )

    corpus, queries, qrels = GenericDataLoader(
        data_folder=str(dataset_path)
    ).load(split=split)

    if not corpus or not queries or not qrels:
        raise ValueError("Dataset loading failed or returned empty data.")

    return corpus, queries, qrels


if __name__ == "__main__":

    corpus, queries, qrels = load_fiqa(split="test")

    print("\n========== FiQA Dataset Information ==========")

    print("Number of documents:", len(corpus))
    print("Number of queries:", len(queries))
    print("Number of query relevance entries:", len(qrels))

    print("\n========== Sample Query ==========")

    query_id = next(iter(queries))
    print("Query ID:", query_id)
    print("Query:", queries[query_id])

    print("\n========== Sample Document ==========")

    document_id = next(iter(corpus))
    print("Document ID:", document_id)
    print("Title:", corpus[document_id].get("title", ""))
    print("Text:", corpus[document_id].get("text", "")[:300])

    print("\n========== Sample Relevance ==========")

    print("Relevant documents:", qrels.get(query_id, {}))

    print("\nFiQA dataset loaded successfully!")
