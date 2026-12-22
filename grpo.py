"""GRPO on top of the SFT adapter.   python grpo.py [steps]
Reward = correct final state, minus a small charge for generated tokens (only when correct)."""
import sys

from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from env import SYSTEM, AssistantEnv, make_split
from evaluate import load
from sft import LORA

TOKEN_CHARGE = 0.3  # share of the reward lost at 600 completion tokens


def reward(environments, completion_ids, **kwargs):
    ok = [float(e._success()) for e in environments]
    if kwargs.get("log_metric"):
        kwargs["log_metric"]("success", sum(ok) / len(ok))
    return [o * (1 - TOKEN_CHARGE * min(1, len(c) / 600)) for o, c in zip(ok, completion_ids)]


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    model, tok = load("adapters/sft2")  # SFT merged in, GRPO trains a fresh LoRA
    model.save_pretrained("adapters/sft_merged")
    model.name_or_path = model.config._name_or_path = "adapters/sft_merged"  # recorded as the GRPO adapter's base
    ds = Dataset.from_list([{"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t["query"]}],
                             "task": t["task"]} for t in make_split("train", steps * 4, 1)])
    trainer = GRPOTrainer(
        model=model, processing_class=tok, reward_funcs=reward, train_dataset=ds, environment_factory=AssistantEnv,
        peft_config=LoraConfig(**LORA),
        args=GRPOConfig(output_dir="adapters/grpo_run", max_steps=steps, learning_rate=3e-5, temperature=1.2,
                        per_device_train_batch_size=8, gradient_accumulation_steps=4, num_generations=8,
                        max_completion_length=900, max_tool_calling_iterations=7, bf16=True, logging_steps=1,
                        save_steps=50, report_to="none", chat_template_kwargs={"enable_thinking": False},
                        log_completions=False))
    trainer.train()
    trainer.save_model("adapters/grpo")
    trainer.state.save_to_json("results/grpo_log.json")
