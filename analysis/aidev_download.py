"""One-time DOWNLOAD of the AIDev curated-subset parquet files into the project.

This is the ONLY script that touches the network. After running it once, every other
AIDev script reads from local files under  data/aidev/raw/  -- nothing else queries HF.

We download every parquet config EXCEPT the three `all_*` census files (932K-PR
metadata-only, ~340 MB, no diffs -> we don't use them). That leaves the curated
">100-star" subset + the human-PR comparison set (~625 MB total).

Run:  cd analysis && ../.venv/bin/python aidev_download.py
Idempotent: files already present are skipped.
"""
import os

from huggingface_hub import HfApi, hf_hub_download

REPO = "hao-li/AIDev"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "aidev", "raw")


def main():
    os.makedirs(RAW, exist_ok=True)
    api = HfApi()
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset")
                   if f.endswith(".parquet") and not f.startswith("all_"))
    print(f"target: {RAW}\n{len(files)} curated parquet files to ensure locally:\n")
    for f in files:
        dest = os.path.join(RAW, f)
        if os.path.exists(dest):
            print(f"  skip (exists)  {f}")
            continue
        print(f"  downloading    {f} ...", flush=True)
        hf_hub_download(repo_id=REPO, repo_type="dataset", filename=f, local_dir=RAW)
    print(f"\ndone. local AIDev raw dataset -> {RAW}")


if __name__ == "__main__":
    main()
