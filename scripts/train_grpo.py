"""Config-driven Stage 3 GRPO / RLVR trainer using verifiable tri-lingual phonetic rewards."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rewards.rlvr_rewards import (
    format_reward_fn,
    non_leak_reward_fn,
    phonetic_accuracy_reward_fn,
    style_length_reward_fn,
)


def load_config(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run_grpo(cfg: Dict[str, Any]) -> None:
    from datasets import load_dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import get_chat_template

    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    r_cfg = cfg["rewards"]
    t_cfg = cfg["training"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=m_cfg["base_or_adapter"],
        max_seq_length=int(m_cfg["max_seq_length"]),
        dtype=None,
        load_in_4bit=bool(m_cfg.get("load_in_4bit", True)),
    )
    tokenizer = get_chat_template(tokenizer, chat_template=m_cfg.get("chat_template", "qwen-2.5"))

    ds = load_dataset("json", data_files=d_cfg["prompts_file"], split="train")
    use_bf16 = bool(is_bfloat16_supported())

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            format_reward_fn,
            phonetic_accuracy_reward_fn,
            non_leak_reward_fn,
            style_length_reward_fn,
        ],
        train_dataset=ds,
        args=GRPOConfig(
            reward_weights=[
                float(r_cfg.get("format_weight", 1.0)),
                float(r_cfg.get("phonetic_weight", 2.0)),
                float(r_cfg.get("non_leak_weight", 0.5)),
                float(r_cfg.get("style_length_weight", 0.5)),
            ],
            per_device_train_batch_size=int(t_cfg["per_device_train_batch_size"]),
            gradient_accumulation_steps=int(t_cfg["gradient_accumulation_steps"]),
            num_generations=int(t_cfg.get("num_generations", 4)),
            max_prompt_length=int(t_cfg.get("max_prompt_length", 256)),
            max_completion_length=int(t_cfg.get("max_completion_length", 256)),
            num_train_epochs=float(t_cfg["num_train_epochs"]),
            learning_rate=float(t_cfg["learning_rate"]),
            warmup_steps=int(t_cfg.get("warmup_steps", 20)),
            lr_scheduler_type=t_cfg.get("lr_scheduler_type", "cosine"),
            optim=t_cfg.get("optim", "adamw_8bit"),
            fp16=not use_bf16,
            bf16=use_bf16,
            logging_steps=int(t_cfg.get("logging_steps", 10)),
            save_steps=int(t_cfg.get("save_steps", 100)),
            save_total_limit=int(t_cfg.get("save_total_limit", 2)),
            seed=int(t_cfg.get("seed", 3407)),
            output_dir=t_cfg["output_dir"],
            report_to="none",
        ),
    )

    trainer.train()
    save_dir = t_cfg["final_save_dir"]
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved GRPO/RLVR model to {save_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 GRPO/RLVR training from YAML config.")
    parser.add_argument("--config", type=Path, default=Path("configs/grpo_rlvr_config.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dry_run:
        print(
            f"Dry-run OK: stage={cfg['stage']}, base={cfg['model']['base_or_adapter']}, "
            f"num_generations={cfg['training']['num_generations']}, rewards={cfg['rewards']}"
        )
        return
    run_grpo(cfg)


if __name__ == "__main__":
    main()
