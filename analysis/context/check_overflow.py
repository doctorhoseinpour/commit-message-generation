#!/usr/bin/env python3
"""Definitive overflow check: build the REAL CMMS prompt for every call (actual top-10 retrieval),
tokenize with the real Llama-3.1 tokenizer, and count how many (prompt + output cap) exceed 16K/32K.

aspect call : [system] + actual top-10 exemplars + query_msg(body) ; +30 out
change-step : [CMMS_SYS] + get_changes(before,after) + before_summary + suffix ; +1000 out
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_summaries as G
import torch
from sentence_transformers import util
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = ROOT / "analysis/context/out/code_context_366_truth.jsonl"
INDEX = ROOT / "analysis/context/out/fewshot_index.pt"
TOK = AutoTokenizer.from_pretrained("hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
def ntok(s): return len(TOK.encode(s, add_special_tokens=False))

base = len(TOK.apply_chat_template([{"role": "user", "content": ""}], tokenize=True))
per = len(TOK.apply_chat_template([{"role": "user", "content": ""}, {"role": "assistant", "content": ""}], tokenize=True)) - base
def ovh(n): return base + per * (n - 1) + 8

print("loading index + precomputing per-exemplar token costs ...", file=sys.stderr)
idx = torch.load(INDEX)
dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]/1e9 > 1.2 else "cpu"
from sentence_transformers import SentenceTransformer
emb_model = SentenceTransformer("flax-sentence-embeddings/st-codesearch-distilroberta-base", device=dev)
cost = {}      # per aspect: tensor of token cost for each exemplar (query_msg(code)+comment+roles)
for a in G.ASPECTS:
    cost[a] = [ntok(G.query_msg(c)) + ntok(cm) + 8 for c, cm in zip(idx[a]["codes"], idx[a]["comments"])]
    idx[a]["emb"] = idx[a]["emb"].to(dev)

sys_tok = {a: ntok(G.ZERO[a]) for a in G.ASPECTS}
cmms_sys_tok = ntok(G.CMMS_SYS)
records = [json.loads(l) for l in open(CTX)]

# gather unique bodies (doc-removed) to embed once
def body_for(m):
    k = G.kind(m)
    raw = m["after_body"] if k == "added" else m["before_body"]   # cmms: modified/deleted -> before
    return G.remove_comments(raw)
bodies = []
seen = {}
for rec in records:
    for m in rec["methods"]:
        b = body_for(m)
        if b not in seen:
            seen[b] = len(bodies); bodies.append(b)
print(f"unique bodies to embed: {len(bodies)}", file=sys.stderr)
B = emb_model.encode(bodies, batch_size=64, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)

WIN = {"16K": 16384, "32K": 32768}
aspect_over = {k: 0 for k in WIN}; change_over = {k: 0 for k in WIN}
n_aspect = n_change = 0
max_aspect = (0, None); max_change = (0, None)

for rec in records:
    for m in rec["methods"]:
        k = G.kind(m)
        bi = seen[body_for(m)]
        bt = ntok(G.query_msg(bodies[bi]))
        for a in G.ASPECTS:
            scores = util.cos_sim(B[bi], idx[a]["emb"])[0]
            kk = min(10, len(cost[a]))
            top = torch.topk(scores, k=kk).indices.tolist()
            pack = sum(cost[a][i] for i in top)
            prompt = sys_tok[a] + pack + bt + ovh(1 + 2*kk + 1) + 30
            n_aspect += 1
            if prompt > max_aspect[0]: max_aspect = (prompt, (rec["sha"][:8], m["name"], a))
            for w, lim in WIN.items():
                if prompt > lim: aspect_over[w] += 1
        if k == "modified":
            n_change += 1
            user = G.get_changes(G.remove_comments(m["before_body"]), G.remove_comments(m["after_body"]))
            prompt = cmms_sys_tok + ntok(user) + 200 + 25 + ovh(2) + 1000
            if prompt > max_change[0]: max_change = (prompt, (rec["sha"][:8], m["name"]))
            for w, lim in WIN.items():
                if prompt > lim: change_over[w] += 1

print(f"\nASPECT calls = {n_aspect}  (REAL retrieval)")
print(f"  max prompt+out = {max_aspect[0]} tok  @ {max_aspect[1]}")
print(f"  overflow: 16K={aspect_over['16K']}   32K={aspect_over['32K']}")
print(f"\nCHANGE-STEP calls = {n_change}")
print(f"  max prompt+out = {max_change[0]} tok  @ {max_change[1]}")
print(f"  overflow: 16K={change_over['16K']}   32K={change_over['32K']}")
print(f"\nTOTAL calls = {n_aspect + n_change}   overflow@16K = {aspect_over['16K']+change_over['16K']}   overflow@32K = {aspect_over['32K']+change_over['32K']}")
