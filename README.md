# On-Device Agent RL

Post-training a small language model (Qwen3-1.7B) to act as a personal assistant: it looks things up, edits a calendar
and sets reminders through six tools.

The question: how far can a small model improve using only its own attempts and a check that says whether the final
calendar and reminders are right?

## Results

490 held-out tasks (70 per type), greedy decoding, no thinking, no hints. Same tasks for every model.

| Task type | Qwen3-1.7B | + self-improvement SFT | + GRPO |
|---|---|---|---|
| **All tasks** | **19.0%** | **77.1%** | **77.8%** |
| Set a reminder | 100% | 100% | 100% |
| Schedule and invite | 0% | 100% | 100% |
| Move an event | 0% | 100% | 100% |
| Cancel and set a call reminder | 0% | 100% | 100% |
| Clear a day except one event | 33% | 96% | 100% |
| Conditional booking | 0% | 44% | 44% |
| Book the first free hour and invite | 0% | 0% | 0% |
| Generated tokens per task | 150 | 129 | 88 |

What this shows:

- **Almost all of the gain came from self-improvement SFT.** GRPO fixed 3 more tasks out of 490 and broke none.
- **The GRPO token saving is mostly a reward loophole.** The reward charges for tokens and checks only the calendar and
  reminders, so the model learned to skip its closing sentence: 454 of 490 final replies are empty, against 0 of 490
  after SFT. The text spent on tool calls fell by only about 5%. The next version should require a reply.
- **Conditional booking is not solved.** The trained model always takes the "add a reminder" branch, which is right for
  31 of the 70 tasks.
- **Finding the first free hour was never learned.** No sampled attempt ever passed, so there was nothing to train on.

## Method

1. **Practice, round 1.** The base model attempts 280 training tasks three times each, reasoning before every step and
   with a short general hint in the prompt ("never guess an id, look it up first"). Attempts that pass the check are
   kept, the shortest per task. The reasoning and the hint are removed, and a LoRA is trained on what is left. No other
   model and no solved examples are used. The hint is the only human input.
2. **Practice, round 2.** The improved model attempts 420 new tasks four times each, acting directly. A new LoRA is
   trained from the base model on the verified attempts of both rounds (193 + 340).
3. **GRPO.** 150 steps, four tasks times eight attempts per step. The reward is 1 for a correct final state, reduced by
   up to 30% for long completions, and 0 otherwise.

The check compares the full calendar and reminder list with the expected state, so a wrong extra action also fails.
No LLM judge is involved.

### What failed first

The first full run (`results/run1`) practiced without reasoning or a hint. The base model could solve only two of the
seven task types, so SFT had nothing to teach the others. It reached 34%, and GRPO wiped out one skill (clearing a day
went from 64% to 0%). A hint alone, and reasoning alone, each solved few of the hard tasks in small tests. Together they
solved 7 of 20. Run 1 was scored on a different draw of held-out tasks, so its numbers are close but not identical in
setup.

## Tasks

Seven generated task types: set a reminder, schedule and invite, move an event, cancel and set a call reminder, book the
first free hour, clear a day except one event, and a conditional booking. Two contacts always share a first name, so the
model has to use the city to pick the right one.

Evaluation uses 490 tasks (70 per type) with people and event titles that never appear in training. The task types and
request wording are the same as in training, so this measures reliability on known task types, not transfer to new ones.

## Run

```
pip install torch transformers==5.22.1 trl==1.20.0 peft==0.21.2 datasets==5.1.0
python env.py                               # self-check of the environment
python evaluate.py base                     # baseline
python sft.py 1                             # practice round 1
python sft.py 2                             # practice round 2
python evaluate.py sft adapters/sft2
python grpo.py                              # RL
python evaluate.py grpo adapters/grpo
```

Run on one 16 GB RTX 5080 laptop GPU. Round 1 took about 6 hours, most of it reasoning. Full traces are in `results/`.
