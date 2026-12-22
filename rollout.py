"""Batched multi-turn rollouts with plain `generate`."""
import json
import re

import torch

from env import HINT, SYSTEM, TOOLS, AssistantEnv

CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
NO_THINK = "<think>\n\n</think>\n\n"
NEXT = "<|im_start|>assistant\n" + NO_THINK


def prompt_text(tok, query, hint=False):
    env = AssistantEnv()
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM + (HINT if hint else "")}, {"role": "user", "content": query}],
        tools=[getattr(env, t) for t in TOOLS], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def run_calls(env, text):
    """Execute every tool call in one assistant turn. Returns the tool responses."""
    out = []
    for raw in CALL.findall(text):
        try:
            c = json.loads(raw)
            if c["name"] not in TOOLS:
                raise ValueError(f"unknown tool {c['name']}")
            out.append(str(getattr(env, c["name"])(**c["arguments"])))
        except Exception as e:  # the model sees its own mistakes
            out.append(json.dumps({"error": str(e)}))
    return out


@torch.no_grad()
def rollout(model, tok, tasks, max_turns=8, max_new=256, batch=24, think=False, hint=False, **gen):
    """Returns per task: success, generated tokens, turns, and (text, is_model) segments.

    With think=True the model reasons before every step, and the reasoning is dropped from the stored
    trace. The result is a no-thinking trace of what the thinking model did."""
    results = []
    tok.padding_side = "left"
    for s in range(0, len(tasks), batch):
        chunk = tasks[s:s + batch]
        st = []
        for t in chunk:
            env = AssistantEnv()
            env.reset(t["task"])
            st.append({"env": env, "seg": [(prompt_text(tok, t["query"], hint), False)], "tokens": 0, "turns": 0,
                       "done": False})
        for _ in range(max_turns):
            live = [x for x in st if not x["done"]]
            if not live:
                break
            ctx = ["".join(a for a, _ in x["seg"]) for x in live]
            enc = tok([c.removesuffix(NO_THINK) if think else c for c in ctx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            out = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **gen)
            for x, ids in zip(live, out[:, enc.input_ids.shape[1]:]):
                ids = ids[ids != tok.pad_token_id]
                text = tok.decode(ids, skip_special_tokens=False).split("<|im_end|>")[0]
                if think:  # unfinished reasoning leaves no action, so the attempt fails
                    text = text.partition("</think>")[2].strip()
                x["tokens"] += len(ids)
                x["turns"] += 1
                x["seg"].append((text + "<|im_end|>", True))
                resp = run_calls(x["env"], text)
                if not resp:
                    x["done"] = True
                else:
                    body = "\n".join(f"<tool_response>\n{r}\n</tool_response>" for r in resp)
                    x["seg"].append((f"\n<|im_start|>user\n{body}<|im_end|>\n{NEXT}", False))
        for x, t in zip(st, chunk):
            x["seg"][0] = (prompt_text(tok, t["query"]), False)  # stored traces never contain the hint
            results.append({"kind": t["kind"], "query": t["query"], "success": bool(x["done"] and x["env"]._success()),
                            "tokens": x["tokens"], "turns": x["turns"], "seg": x["seg"]})
    return results
