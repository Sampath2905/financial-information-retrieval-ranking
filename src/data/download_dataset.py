import os
from beir import util

def download_fiqa():
    download_url = (
        "https://public.ukp.informatik.tu-darmstadt.de/"
        "thakur/BEIR/datasets/fiqa.zip"
    )

    output_dir = os.path.join("dataset", "raw")

    os.makedirs(output_dir, exist_ok=True)

    print("Downloading FiQA dataset...")

    data_path = util.download_and_unzip(
        download_url,
        output_dir
    )

    print("\nFiQA dataset downloaded successfully!")
    print("Dataset location:", data_path)

    print("\nDataset files:")
    for root, dirs, files in os.walk(data_path):
        for file in files:
            print(os.path.join(root, file))


if __name__ == "__main__":
    download_fiqa()