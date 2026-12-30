"""Config-driven Stage 1 SFT trainer (Unsloth QLoRA / bf16 LoRA) for cloud GPUs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run_sft(cfg: Dict[str, Any], resume_from_checkpoint: str | None = None) -> None:
    import torch
    from datasets import load_dataset
    from transformers import EarlyStoppingCallback
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import get_chat_template, train_on_responses_only

    m_cfg = cfg["model"]
    l_cfg = cfg["lora"]
    d_cfg = cfg["data"]
    t_cfg = cfg["training"]

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, None: None}
    dtype = dtype_map.get(m_cfg.get("dtype"))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=m_cfg["name"],
        max_seq_length=m_cfg["max_seq_length"],
        dtype=dtype,
        load_in_4bit=bool(m_cfg.get("load_in_4bit", True)),
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=int(l_cfg["r"]),
        target_modules=list(l_cfg["target_modules"]),
        lora_alpha=int(l_cfg["lora_alpha"]),
        lora_dropout=float(l_cfg.get("lora_dropout", 0)),
        bias="none",
        use_gradient_checkpointing=l_cfg.get("use_gradient_checkpointing", "unsloth"),
        random_state=int(t_cfg.get("seed", 3407)),
    )

    tokenizer = get_chat_template(tokenizer, chat_template=m_cfg.get("chat_template", "qwen-2.5"))

    dataset = load_dataset(
        "json",
        data_files={"train": d_cfg["train_file"], "validation": d_cfg["val_file"]},
    )

    def format_batch(examples: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "text": [
                tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
                for convo in examples["messages"]
            ]
        }

    train_ds = dataset["train"].map(format_batch, batched=True)
    val_ds = dataset["validation"].map(format_batch, batched=True)

    callbacks = []
    if t_cfg.get("early_stopping_patience") and t_cfg.get("load_best_model_at_end", True):
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=int(t_cfg["early_stopping_patience"])))

    use_bf16 = bool(is_bfloat16_supported()) if m_cfg.get("dtype") in (None, "bfloat16") else False
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        callbacks=callbacks,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=int(m_cfg["max_seq_length"]),
            packing=bool(d_cfg.get("packing", False)),
            per_device_train_batch_size=int(t_cfg["per_device_train_batch_size"]),
            per_device_eval_batch_size=int(t_cfg["per_device_eval_batch_size"]),
            gradient_accumulation_steps=int(t_cfg["gradient_accumulation_steps"]),
            num_train_epochs=float(t_cfg["num_train_epochs"]),
            learning_rate=float(t_cfg["learning_rate"]),
            warmup_steps=int(t_cfg.get("warmup_steps", 50)),
            lr_scheduler_type=t_cfg.get("lr_scheduler_type", "cosine"),
            optim=t_cfg.get("optim", "adamw_8bit"),
            weight_decay=float(t_cfg.get("weight_decay", 0.01)),
            fp16=not use_bf16,
            bf16=use_bf16,
            logging_steps=int(t_cfg.get("logging_steps", 20)),
            eval_strategy=t_cfg.get("eval_strategy", "steps"),
            eval_steps=int(t_cfg.get("eval_steps", 150)),
            save_strategy=t_cfg.get("save_strategy", "steps"),
            save_steps=int(t_cfg.get("save_steps", 150)),
            save_total_limit=int(t_cfg.get("save_total_limit", 2)),
            load_best_model_at_end=bool(t_cfg.get("load_best_model_at_end", True)),
            metric_for_best_model=t_cfg.get("metric_for_best_model", "eval_loss"),
            seed=int(t_cfg.get("seed", 3407)),
            output_dir=t_cfg["output_dir"],
            report_to="none",
        ),
    )

    if d_cfg.get("train_on_responses_only", True):
        trainer = train_on_responses_only(
            trainer,
            instruction_part=d_cfg.get("instruction_part", "<|im_start|>user\n"),
            response_part=d_cfg.get("response_part", "<|im_start|>assistant\n"),
        )

    stats = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    print(stats)

    save_dir = t_cfg["final_save_dir"]
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved SFT model to {save_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 SFT training from YAML config.")
    parser.add_argument("--config", type=Path, default=Path("configs/sft_7b_t4.yaml"))
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path or 'true'.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and data paths without GPU.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dry_run:
        assert Path(cfg["data"]["train_file"]).exists(), f"Missing {cfg['data']['train_file']}"
        assert Path(cfg["data"]["val_file"]).exists(), f"Missing {cfg['data']['val_file']}"
        print(f"Dry-run OK: stage={cfg['stage']}, model={cfg['model']['name']}, r={cfg['lora']['r']}")
        return

    resume_arg: Any = True if args.resume == "true" else args.resume
    run_sft(cfg, resume_from_checkpoint=resume_arg)


if __name__ == "__main__":
    main()
