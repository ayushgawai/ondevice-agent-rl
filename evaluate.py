"""python evaluate.py NAME [ADAPTER|-] [N]  ->  results/NAME.json (greedy, held-out names, titles and seeds)"""
import collections
import json
import pathlib
import sys
import time

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from env import make_split
from rollout import rollout

MODEL = "Qwen/Qwen3-1.7B"


def no_eco():
    """Windows throttles background processes, which costs ~35% generation speed over SSH."""
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        state = (ctypes.c_ulong * 3)(1, 1, 0)  # PROCESS_POWER_THROTTLING_STATE: control execution speed, off
        k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(state), 12)


def load(adapter=None):
    no_eco()
    base = PeftConfig.from_pretrained(adapter).base_model_name_or_path if adapter else MODEL
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    if adapter:
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    return m.eval(), tok


if __name__ == "__main__":
    name, adapter = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != '-' else None)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 490
    model, tok = load(adapter)
    t0 = time.time()
    r = rollout(model, tok, make_split("eval", n, 2), do_sample=False)
    kinds = collections.defaultdict(list)
    for x in r:
        kinds[x["kind"]].append(x["success"])
    ok = [x for x in r if x["success"]]
    out = {"name": name, "n": n, "success": sum(x["success"] for x in r) / n,
           "tokens_per_task": sum(x["tokens"] for x in r) / n,
           "tokens_per_success": sum(x["tokens"] for x in ok) / max(1, len(ok)),
           "turns_per_task": sum(x["turns"] for x in r) / n,
           "by_kind": {k: sum(v) / len(v) for k, v in kinds.items()}, "seconds": round(time.time() - t0, 1)}
    pathlib.Path("results").mkdir(exist_ok=True)
    json.dump(out, open(f"results/{name}.json", "w"), indent=2)
    with open(f"results/{name}_traces.jsonl", "w", encoding="utf-8") as f:
        for x in r:
            f.write(json.dumps({**x, "seg": "".join(a for a, _ in x["seg"][1:])}) + "\n")
    print(json.dumps(out, indent=2))
