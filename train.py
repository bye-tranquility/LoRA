from __future__ import annotations
import argparse
import csv
import json
import random
from pathlib import Path
from time import perf_counter
from typing import Literal
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import DataCollatorForSeq2Seq, PreTrainedTokenizerBase, set_seed
import predict
import score


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
TABLE = ROOT / "experiments.csv"
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
VARIANTS = {
    "lora8":   dict(r=8,  alpha=16, target="all-linear", nf4=False),
    "lora16":  dict(r=16, alpha=32, target="all-linear", nf4=False),
    "attn16":  dict(r=16, alpha=32, target=ATTENTION,   nf4=False),
    "qlora16": dict(r=16, alpha=32, target="all-linear", nf4=True),
}
DEFAULT_VARIANT = "lora16"


def load_train(seed: int = 42) -> list[dict]:
    """
    Создаёт копии с ответом [], удаляя из них нужный инструмент.

    Args:
        seed: Seed для отбора копий без повторений и перемешивания.

    Returns:
        Перемешанные 5000 исходных примеров и 1250 дополнительных копий с суффиксом _empty.
    """
    rows = predict.read_jsonl(DATA / "train.jsonl")
    candidates = []
    for row in rows:
        needed = {call["name"] for call in row["answers"]}
        if len(needed) != 1:
            continue
        tools = [t for t in row["tools"] if t["name"] not in needed]
        if tools:
            candidates.append({**row, "id": row["id"] + "_empty", "tools": tools, "answers": []})

    rng = random.Random(seed)
    rows.extend(rng.sample(candidates, 1250))
    rng.shuffle(rows)
    return rows


def encode_example(
    row: dict,
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, list[int]]:
    """
    Кодирует промпт и целевой JSON для обучения только на ответе и EOS.

    Args:
        row: Пример с полями query, tools и answers.
        tokenizer: Токенизатор базовой модели.

    Returns:
        input_ids, attention_mask и labels с меткой -100 на позициях промпта.
    """
    prompt = predict.build_prompt(tokenizer, row)
    answer = json.dumps(row["answers"], ensure_ascii=False, separators=(",", ":"))
    prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    input_ids = prefix_ids + target_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prefix_ids) + target_ids,
    }


def train(
    variant: str = DEFAULT_VARIANT,
    *,
    micro_batch_size: int = 2,
    seed: int = 42,
) -> Path:
    """
    Обучает адаптер за одну эпоху и сохраняет замеры ресурсов.

    Args:
        variant: Ключ конфигурации LoRA или QLoRA в VARIANTS.
        micro_batch_size: Число примеров за один проход, делитель 16.
        seed: Зерно для инициализации адаптера и формирования выборки.

    Returns:
        Путь к каталогу сохранённого адаптера PEFT.
    """
    if micro_batch_size <= 0 or 16 % micro_batch_size:
        raise ValueError("Размер микробатча должен быть положительным делителем 16")

    set_seed(seed)
    cfg = VARIANTS[variant]
    model, tokenizer = predict.load_base("qlora" if cfg["nf4"] else "lora")
    if cfg["nf4"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=cfg["r"],
        lora_alpha=cfg["alpha"],
        target_modules=cfg["target"],
    )
    model = get_peft_model(model, lora)
    model.train()

    data = [encode_example(row, tokenizer) for row in load_train(seed)]
    collate = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    cuda = model.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    def backward(batch: list[dict[str, list[int]]]) -> None:
        """
        Накапливает градиенты средней потери по токенам ответа всего батча.

        Args:
            batch: Закодированные примеры для одного шага оптимизатора.

        Returns:
            None. Градиенты накапливаются в параметрах адаптера.
        """
        n_tokens = sum(len(x["labels"]) - x["labels"].count(-100) for x in batch)
        for i in range(0, len(batch), micro_batch_size):
            inputs = collate(batch[i:i + micro_batch_size]).to(model.device)
            labels = F.pad(inputs.pop("labels")[:, 1:], (0, 1), value=-100)
            keep = labels != -100
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                logits = model(**inputs, logits_to_keep=keep).logits
                loss = F.cross_entropy(logits, labels[keep], reduction="sum") / n_tokens
            scaler.scale(loss).backward()

    if cuda:
        backward(data[:micro_batch_size])
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start = perf_counter()
    for i in range(0, len(data), 16):
        backward(data[i:i + 16])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    if cuda:
        torch.cuda.synchronize()
    stats = {
        "train_minutes": (perf_counter() - start) / 60,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else 0,
        "trainable_params": sum(p.numel() for p in params),
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "seed": seed,
    }
    run_dir = RUNS / variant
    adapter = run_dir / "adapter"
    model.save_pretrained(adapter)
    (run_dir / "train_metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return adapter


def evaluate_dev(
    variant: str | None = None,
    *,
    shots: Literal[0, 3] = 0,
) -> dict:
    """
    Оценивает модель на dev и обновляет строку адаптера в experiments.csv.

    Args:
        variant: Имя сохранённого варианта или None для базовой модели.
        shots: Число демонстраций в промпте, 0 или 3.

    Returns:
        Метрики score.score с разбивкой по группам и отдельным примерам.
    """
    run_dir = RUNS / (variant or f"base_{shots}")
    run_dir.mkdir(parents=True, exist_ok=True)
    dev_path = DATA / "dev.jsonl"
    preds = predict.predict(
        run_dir / "adapter" if variant else "none",
        dev_path,
        run_dir / "dev.jsonl",
        shots=shots,
    )
    metrics = score.score(preds, predict.read_jsonl(dev_path))

    if variant:
        stats = json.loads((run_dir / "train_metrics.json").read_text(encoding="utf-8"))
        rows = []
        if TABLE.exists():
            with TABLE.open(encoding="utf-8", newline="") as f:
                rows = [r for r in csv.DictReader(f) if r["name"] != variant]
        result = {
            "name": variant,
            "trainable_params": stats["trainable_params"],
            "train_minutes": stats["train_minutes"],
            "peak_memory_gb": stats["peak_memory_gb"],
            "dev_accuracy": metrics["accuracy"],
        }
        with TABLE.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result.keys())
            writer.writeheader()
            writer.writerows(rows)
            writer.writerow(result)
    return metrics


def main() -> None:
    """
    Запускает базовые замеры, обучение с оценкой или оценку готового адаптера.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baselines", "experiment", "evaluate"), required=True)
    parser.add_argument("--variant", choices=VARIANTS, default=DEFAULT_VARIANT)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "experiment":
        train(args.variant, micro_batch_size=args.micro_batch_size, seed=args.seed)

    variant = None if args.mode == "baselines" else args.variant
    fields = ("accuracy", "name_accuracy", "valid_share", "by_group")
    for shots in ((0, 3) if variant is None else (0,)):
        metrics = evaluate_dev(variant, shots=shots)
        print(variant or f"base_{shots}", {k: metrics[k] for k in fields})


if __name__ == "__main__":
    main()
