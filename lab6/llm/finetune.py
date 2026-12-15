"""finetune.py - fine-tuning LoRA pentru LLM pe chunk-urile din bibliografia cursului.

Rulare (din lab6):  python -m llm.finetune
"""
import os
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from rag.chunking import load_chunks
from rag.log import get_logger

log = get_logger("llm.finetune")

BASE_LLM = os.environ.get("RAG_LLM", "Qwen/Qwen2.5-3B-Instruct")
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
LLM_FINETUNED_DIR = MODELS_DIR / "llm-finetuned"


def prepare_dataset(chunks, tokenizer, max_length=256, max_samples=2500, seed=42):
    """Transforma bucatile de text din carti in secvente tokenizate pentru fine-tuning."""
    texts = [
        f"Course Reference ({c['source']}, page {c['page']}):\n{c['text']}"
        for c in chunks
        if len(c.get("text", "").split()) >= 30
    ]
    rnd = random.Random(seed)
    rnd.shuffle(texts)
    if max_samples and len(texts) > max_samples:
        texts = texts[:max_samples]

    log.info(f"Pregatesc {len(texts)} exemple de antrenare din bibliografia cursului")
    ds = Dataset.from_dict({"text": texts})

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    tokenized = ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    return tokenized


def finetune_llm(
    base_model=BASE_LLM,
    out_dir=LLM_FINETUNED_DIR,
    epochs=1,
    batch_size=8,
    lr=2e-4,
    max_samples=2500,
):
    """Ruleaza fine-tuning LoRA pe chunk-urile salvate de rag.chunking si salveaza local."""
    chunks = load_chunks()

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
    log.info(f"Hardware detectat: CUDA={use_cuda}, dtype={dtype}")

    log.info(f"Incarc tokenizerul si modelul de baza {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="cuda" if use_cuda else "cpu",
        use_kernels=False,   # kernel-urile de pe Hugging Face (liger) cer triton, care nu exista pe Windows
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    trainable, total = model.get_nb_trainable_parameters()
    log.info(f"Parametri antrenabili LoRA: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    train_ds = prepare_dataset(chunks, tokenizer, max_samples=max_samples)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    args = TrainingArguments(
        output_dir=str(MODELS_DIR / "llm-checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=2,
        learning_rate=lr,
        warmup_steps=0.05,
        bf16=use_bf16,
        fp16=(use_cuda and not use_bf16),
        dataloader_num_workers=4 if use_cuda else 0,
        logging_steps=25,
        save_strategy="no",
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
    )

    log.info("Pornesc fine-tuning-ul LLM-ului...")
    trainer.train()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    log.info(f"Adaptorul LLM fine-tuned a fost salvat in {out_path}")
    return out_path


if __name__ == "__main__":
    finetune_llm()
