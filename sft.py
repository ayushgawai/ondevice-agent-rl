"""Self-improvement round: sample the base model on training tasks, keep only verified successes
(shortest per task), then LoRA fine-tune on them.   python sft.py ROUND"""
import collections
import json
import pathlib
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model

from env import make_split
from evaluate import load
from rollout import rollout

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"])

if __name__ == "__main__":
    rnd = int(sys.argv[1])
    n, k = (280, 3) if rnd == 1 else (420, 4)
    model, tok = load(f"adapters/sft{rnd - 1}" if rnd > 1 else None)
    t0 = time.time()
    tasks = make_split("train", n, f"sft{rnd}")
    # Round 1: the base model reasons before each step. Later rounds: the improved model acts directly.
    how = (dict(think=True, max_new=1024, batch=32, temperature=0.6, top_p=0.95, top_k=20) if rnd == 1
           else dict(temperature=1.0, top_p=0.95))
    r = rollout(model, tok, [t for t in tasks for _ in range(k)], hint=True, do_sample=True, **how)
    best = {}
    for i, x in enumerate(r):
        if x["success"] and (i // k not in best or x["tokens"] < best[i // k]["tokens"]):
            best[i // k] = x
    stats = {"round": rnd, "tasks": n, "samples_per_task": k, "sample_success": sum(x["success"] for x in r) / len(r),
             "tasks_solved": len(best), "solved_by_kind": collections.Counter(x["kind"] for x in best.values()),
             "sampling_seconds": round(time.time() - t0)}
    print(json.dumps(stats), flush=True)
    pathlib.Path("data").mkdir(exist_ok=True)
    json.dump(list(best.values()), open(f"data/round{rnd}.json", "w"))
    # Every round retrains from the base model on all verified successes so far.
    kept = [x for i in range(1, rnd + 1) for x in json.load(open(f"data/round{i}.json"))]
    if rnd > 1:
        del model
        torch.cuda.empty_cache()
        model, _ = load()

    data = []
    for x in kept:
        ids, labels = [], []
        for text, is_model in x["seg"]:
            t = tok(text, add_special_tokens=False).input_ids
            ids += t
            labels += t if is_model else [-100] * len(t)
        data.append((ids, labels))
    model = get_peft_model(model, LoraConfig(**LORA))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    rng, acc, step = random.Random(0), 8, 0
    for epoch in range(2):
        rng.shuffle(data)
        for i, (ids, labels) in enumerate(data):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=torch.tensor([ids]).cuda(), labels=torch.tensor([labels]).cuda()).loss
            (loss / acc).backward()
            if (i + 1) % acc == 0 or i + 1 == len(data):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    print(f"epoch {epoch} step {step} loss {loss.item():.4f}", flush=True)
    model.save_pretrained(f"adapters/sft{rnd}")
    pathlib.Path("results").mkdir(exist_ok=True)
    json.dump({**stats, "steps": step, "seconds": round(time.time() - t0)}, open(f"results/sft{rnd}_stats.json", "w"), indent=2)
