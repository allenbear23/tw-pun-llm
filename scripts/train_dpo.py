"""Config-driven Stage 2 DPO preference alignment trainer (Unsloth + TRL DPOTrainer)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run_dpo(cfg: Dict[str, Any]) -> None:
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer
    from unsloth import FastLanguageModel, PatchDPOTrainer, is_bfloat16_supported
    from unsloth.chat_templates import get_chat_template

    PatchDPOTrainer()
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    t_cfg = cfg["training"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=m_cfg["base_or_adapter"],
        max_seq_length=int(m_cfg["max_seq_length"]),
        dtype=None,
        load_in_4bit=bool(m_cfg.get("load_in_4bit", True)),
    )
    tokenizer = get_chat_template(tokenizer, chat_template=m_cfg.get("chat_template", "qwen-2.5"))

    data_files = {"train": d_cfg["train_file"]}
    if d_cfg.get("val_file") and Path(d_cfg["val_file"]).exists():
        data_files["validation"] = d_cfg["val_file"]
    ds = load_dataset("json", data_files=data_files)

    use_bf16 = bool(is_bfloat16_supported())
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        processing_class=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
        args=DPOConfig(
            per_device_train_batch_size=int(t_cfg["per_device_train_batch_size"]),
            per_device_eval_batch_size=int(t_cfg.get("per_device_eval_batch_size", 2)),
            gradient_accumulation_steps=int(t_cfg["gradient_accumulation_steps"]),
            num_train_epochs=float(t_cfg["num_train_epochs"]),
            learning_rate=float(t_cfg["learning_rate"]),
            beta=float(t_cfg.get("beta", 0.1)),
            warmup_steps=int(t_cfg.get("warmup_steps", 20)),
            lr_scheduler_type=t_cfg.get("lr_scheduler_type", "cosine"),
            optim=t_cfg.get("optim", "adamw_8bit"),
            fp16=not use_bf16,
            bf16=use_bf16,
            max_prompt_length=int(t_cfg.get("max_prompt_length", 384)),
            max_length=int(t_cfg.get("max_length", 1024)),
            logging_steps=int(t_cfg.get("logging_steps", 10)),
            eval_strategy=t_cfg.get("eval_strategy", "steps") if "validation" in ds else "no",
            eval_steps=int(t_cfg.get("eval_steps", 100)),
            save_strategy=t_cfg.get("save_strategy", "steps"),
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
    print(f"Saved DPO model to {save_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 DPO training from YAML config.")
    parser.add_argument("--config", type=Path, default=Path("configs/dpo_config.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dry_run:
        print(f"Dry-run OK: stage={cfg['stage']}, base={cfg['model']['base_or_adapter']}, beta={cfg['training']['beta']}")
        return
    run_dpo(cfg)


if __name__ == "__main__":
    main()
