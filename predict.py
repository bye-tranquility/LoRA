from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Literal, Sequence
import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
DEMO_IDS = ("tr_1753", "tr_2235", "tr_1836")
SYSTEM_PROMPT = (
    'Return only a JSON array of tool calls. Each call must have "name" and '
    '"arguments". Use only the listed tools. Preserve JSON value types. '
    'If no tool fits, return [].'
)


def read_jsonl(path: str | Path) -> list[dict]:
    """
    Читает непустые строки JSONL.

    Args:
        path: Путь к файлу.

    Returns:
        Список объектов JSON.
    """
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_base(
    mode: Literal["predict", "lora", "qlora"] = "predict",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """
    Загружает Qwen3.5-0.8B и токенизатор.

    Args:
        mode: predict для генерации, lora для обучения с весами FP32 или qlora для обучения с четырёхбитными весами NF4.

    Returns:
        Базовая модель и токенизатор с левым паддингом для генерации
        или правым для обучения.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.padding_side = "left" if mode == "predict" else "right"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    quantization = None
    if mode == "qlora":
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        device_map=device,
        dtype=torch.float32 if mode == "lora" or device == "cpu" else torch.float16,
        quantization_config=quantization,
    )
    model.config.use_cache = mode == "predict"
    return model, tokenizer


def build_prompt(
    tokenizer: PreTrainedTokenizerBase,
    row: dict,
    examples: Sequence[dict] = (),
) -> str:
    """
    Формирует диалог Qwen до начала ответа на текущий запрос.

    Args:
        tokenizer: Токенизатор с шаблоном чата Qwen.
        row: Текущий пример, из которого берутся только query и tools.
        examples: Размеченные примеры для демонстрации формата ответа.

    Returns:
        Текст промпта с отключённым режимом рассуждений.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for i, item in enumerate((*examples, row)):
        user_msg = json.dumps(
            {"query": item["query"], "tools": item["tools"]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        messages.append({"role": "user", "content": user_msg})
        if i < len(examples):
            asst_msg = json.dumps(item["answers"], ensure_ascii=False, separators=(",", ":"))
            messages.append({"role": "assistant", "content": asst_msg})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def parse_calls(text: str) -> list[dict] | None:
    """
    Разбирает JSON-массив вызовов с полями name и arguments.

    Args:
        text: Продолжение модели без промпта и служебных токенов.

    Returns:
        Список вызовов, [] при отказе от вызова или None при ошибке формата.
    """
    try:
        calls = json.loads(text)
        json.dumps(calls, allow_nan=False)
    except ValueError:
        return None
    if not isinstance(calls, list):
        return None
    for call in calls:
        if not (
            isinstance(call, dict)
            and isinstance(call.get("name"), str)
            and isinstance(call.get("arguments"), dict)
        ):
            return None
    return calls


def predict(
    adapter: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    *,
    shots: Literal[0, 3] = 0,
    batch_size: int = 8,
) -> list[dict]:
    """
    Генерирует ответы жадным декодированием и записывает их в JSONL.

    Args:
        adapter: Каталог адаптера, его ID на Hugging Face или "none" для базы.
        input_path: Файл запросов с полями id, query и tools.
        output_path: Файл предсказаний с полями id и calls.
        shots: Число демонстраций из train, 0 или 3.
        batch_size: Число запросов в одном батче.

    Returns:
        Записанные предсказания в порядке входных строк.
    """
    examples = []
    if shots == 3:
        train_path = Path(__file__).parent / "data/train.jsonl"
        demos = {r["id"]: r for r in read_jsonl(train_path) if r["id"] in DEMO_IDS}
        examples = [demos[key] for key in DEMO_IDS]

    rows = read_jsonl(input_path)
    model, tokenizer = load_base()
    if adapter != "none":
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()

    predictions = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            prompts = [build_prompt(tokenizer, row, examples) for row in batch]
            inputs = tokenizer(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to(model.device)
            output = model.generate(
                **inputs,
                max_new_tokens=320,
                do_sample=False,
                num_beams=1,
                eos_token_id=[tokenizer.eos_token_id, model.config.eos_token_id],
                pad_token_id=tokenizer.pad_token_id,
            )
            tokens = output[:, inputs["input_ids"].shape[1]:]
            texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            predictions.extend(
                {"id": row["id"], "calls": parse_calls(text)}
                for row, text in zip(batch, texts, strict=True)
            )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return predictions


def main() -> None:
    """
    Запускает генерацию с параметрами из командной строки.

    Args:
        Нет. Параметры читает argparse.

    Returns:
        None. Предсказания записываются в файл из --output.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shots", type=int, choices=(0, 3), default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    predict(args.adapter, args.input, args.output, shots=args.shots, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
