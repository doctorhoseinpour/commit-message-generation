#!/usr/bin/env python3
"""Build the faithful few-shot retrieval index from OMEGA/Geng et al.'s TLCodeSum train pool.

Faithful to find_examples_tlc_training_SUM.py: same pool (program_contexts/tlcodesum.train), same
embedding model (flax-sentence-embeddings/st-codesearch-distilroberta-base), same cosine top-k.
Difference from the released global .pt: we store embeddings PER ASPECT (so the index aligns with
the per-aspect code list get_data() returns) -- the semantically-correct form of the retrieval; the
released flat .pt had a cross-category indexing ambiguity (categories have unequal lengths).

Output: analysis/context/out/fewshot_index.pt = {aspect: {"codes":[...],"comments":[...],"emb":Tensor}}
"""
import json, sys, time
from collections import defaultdict
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "omega/CMG/program_contexts/tlcodesum.train"
OUT = ROOT / "analysis/context/out/fewshot_index.pt"
ASPECTS = ["what", "why", "usage", "done", "property"]

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        free = torch.cuda.mem_get_info()[0] / 1e9 if device == "cuda" else 0
        if device == "cuda" and free < 1.2:
            device = "cpu"
    except Exception:
        device = "cpu"
    print(f"embedding device={device}")
    model = SentenceTransformer("flax-sentence-embeddings/st-codesearch-distilroberta-base", device=device)

    pools = defaultdict(lambda: {"codes": [], "comments": []})
    for l in open(TRAIN):
        l = l.strip()
        if not l:
            continue
        s = json.loads(l)
        lab = s.get("label")
        if lab in pools or lab in ASPECTS:
            pools[lab]["codes"].append(s.get("raw_code"))
            pools[lab]["comments"].append(s.get("comment"))
    print("pool sizes:", {a: len(pools[a]["codes"]) for a in ASPECTS})

    index = {}
    for a in ASPECTS:
        codes = pools[a]["codes"]
        t0 = time.time()
        emb = model.encode(codes, batch_size=32, convert_to_tensor=True,
                           show_progress_bar=False, normalize_embeddings=True)
        index[a] = {"codes": codes, "comments": pools[a]["comments"], "emb": emb.cpu()}
        print(f"  {a}: {len(codes)} codes embedded in {time.time()-t0:.0f}s  emb={tuple(emb.shape)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(index, OUT)
    print(f"wrote {OUT}  ({OUT.stat().st_size/1e6:.0f} MB)")

if __name__ == "__main__":
    main()
