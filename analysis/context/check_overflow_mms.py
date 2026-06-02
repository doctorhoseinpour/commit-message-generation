#!/usr/bin/env python3
"""MMS (candidate C) overflow check — REAL top-10 retrieval, real Llama-3.1 tokenizer.
MMS: modified -> before(5 aspects)+after(5); added -> after(5); deleted -> before(5). Docs KEPT
(OMG does not strip). Output cap 30/aspect. Counts (prompt+30) calls exceeding 16K/32K.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_summaries as G
import torch
from sentence_transformers import util, SentenceTransformer
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = ROOT / "analysis/context/out/code_context_366_truth.jsonl"
INDEX = ROOT / "analysis/context/out/fewshot_index.pt"
TOK = AutoTokenizer.from_pretrained("hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
def ntok(s): return len(TOK.encode(s, add_special_tokens=False))
base = len(TOK.apply_chat_template([{"role": "user", "content": ""}], tokenize=True))
per = len(TOK.apply_chat_template([{"role": "user", "content": ""}, {"role": "assistant", "content": ""}], tokenize=True)) - base
def ovh(n): return base + per * (n - 1) + 8

idx = torch.load(INDEX)
dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]/1e9 > 1.2 else "cpu"
emb_model = SentenceTransformer("flax-sentence-embeddings/st-codesearch-distilroberta-base", device=dev)
cost = {a: [ntok(G.query_msg(c)) + ntok(cm) + 8 for c, cm in zip(idx[a]["codes"], idx[a]["comments"])] for a in G.ASPECTS}
for a in G.ASPECTS:
    idx[a]["emb"] = idx[a]["emb"].to(dev)
sys_tok = {a: ntok(G.ZERO[a]) for a in G.ASPECTS}
records = [json.loads(l) for l in open(CTX)]

# MMS body selection, docs KEPT (no remove_comments)
def bodies_for(m):
    k = G.kind(m)
    if k == "added": return [m["after_body"]]
    if k == "deleted": return [m["before_body"]]
    return [m["before_body"], m["after_body"]]   # modified -> both

seen, bodies = {}, []
for rec in records:
    for m in rec["methods"]:
        for b in bodies_for(m):
            if b not in seen:
                seen[b] = len(bodies); bodies.append(b)
print(f"unique bodies to embed: {len(bodies)}", file=sys.stderr)
B = emb_model.encode(bodies, batch_size=64, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)

WIN = {"16K": 16384, "32K": 32768}
over = {k: 0 for k in WIN}; n = 0; mx = (0, None)
for rec in records:
    for m in rec["methods"]:
        for b in bodies_for(m):
            bi = seen[b]; bt = ntok(G.query_msg(b))
            for a in G.ASPECTS:
                scores = util.cos_sim(B[bi], idx[a]["emb"])[0]
                kk = min(10, len(cost[a]))
                top = torch.topk(scores, k=kk).indices.tolist()
                prompt = sys_tok[a] + sum(cost[a][i] for i in top) + bt + ovh(1 + 2*kk + 1) + 30
                n += 1
                if prompt > mx[0]: mx = (prompt, (rec["sha"][:8], m["name"], a))
                for w, lim in WIN.items():
                    if prompt > lim: over[w] += 1
print(f"\nMMS aspect calls = {n}")
print(f"  max prompt+out = {mx[0]} tok  @ {mx[1]}")
print(f"  overflow: 16K={over['16K']}   32K={over['32K']}")
