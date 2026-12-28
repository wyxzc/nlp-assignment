"""Train Group A or Group B DPO model on Qwen2.5-3B-Instruct with LoRA."""

import argparse
import json
import os
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl_as_conv_dataset(path: Path):
    from datasets import Dataset

    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append({
                "prompt": [{"role": "user", "content": r["prompt"]}],
                "chosen": [{"role": "assistant", "content": r["chosen"]}],
                "rejected": [{"role": "assistant", "content": r["rejected"]}],
            })
    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dpo_qwen25_3b.yaml")
    parser.add_argument("--group", choices=["groupA", "groupB", "groupC", "groupD"], required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "datas/dpo")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = args.out_dir or (ROOT / "outputs" / f"dpo_{args.group}")
    log_dir = args.log_dir or (ROOT / "logs" / f"dpo_{args.group}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    set_seed(cfg["seed"])
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    model_path = cfg["model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    data_group = "groupA" if args.group == "groupD" else args.group
    train_ds = load_jsonl_as_conv_dataset(args.data_dir / f"train_{data_group}.jsonl")
    eval_ds = load_jsonl_as_conv_dataset(args.data_dir / f"val_{data_group}.jsonl")
    ld_alpha = 0.5 if args.group == "groupD" else None

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if cfg.get("bf16", True) else torch.float16,
        device_map="auto",
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = DPOConfig(
        output_dir=str(out_dir),
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        beta=cfg["beta"],
        loss_type=cfg["loss_type"],
        ld_alpha=ld_alpha,
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_steps=cfg["warmup_steps"],
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        max_length=cfg["max_length"],
        bf16=cfg["bf16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=cfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        save_strategy=cfg["save_strategy"],
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT mode automatically disables adapter for frozen ref_model
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    t0 = time.time()
    train_result = trainer.train()
    elapsed = time.time() - t0

    eval_metrics = trainer.evaluate()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    summary = {
        "group": args.group,
        "data_group": data_group,
        "ld_alpha": ld_alpha,
        "config": cfg,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        "elapsed_seconds": round(elapsed, 2),
        "max_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0,
        "train_metrics": train_result.metrics,
        "eval_metrics": eval_metrics,
        "log_history": trainer.state.log_history,
    }
    (log_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[{args.group}] Finished in {elapsed:.1f}s. Final eval metrics: {eval_metrics}")


if __name__ == "__main__":
    main()
