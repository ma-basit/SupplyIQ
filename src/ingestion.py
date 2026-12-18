from huggingface_hub import hf_hub_download

from src.config import RAW_DIR

REPO_ID = "Dingdong-Inc/FreshRetailNet-LT"

FILES = [
    "data/train.parquet",
    "data/eval.parquet"
]


def ingest_all():
    for file in FILES:
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=file,
            repo_type="dataset",
            local_dir=RAW_DIR.parent
        )

        print(f"Downloaded: {path}")


if __name__ == "__main__":
    ingest_all()