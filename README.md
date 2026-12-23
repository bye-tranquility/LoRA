# ДЗ 3. LoRA: учим маленькую модель вызывать инструменты (README)
## Айкашев Максим Сергеевич Б05-327в

[Hugging Face Adapter](https://huggingface.co/bye-tranquility/qwen3.5-0.8b-tools-lora16) | [Замеры экспериментов](experiments.csv) | [Отчёт](report.md) | [Исходное условие задания](https://github.com/Dustin-RS/LLM_MIPT/blob/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw03_lora_tools/README.md)

### Как воспроизвести решение

В Colab нужно использовать PyTorch 2.14.1+cu130

Установить зависимости:
```bash
python -m pip install -r requirements.txt
```
Скачать данные:
```bash
set -e
src=https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw03_lora_tools
mkdir -p data
for file in score.py data/train.jsonl data/dev.jsonl data/test_inputs.jsonl; do
    test -f "$file" || curl -fsSL "$src/$file" -o "$file"
done
```

### Инференс (перегенерация ответов)

Эти команды перезапишут `test_answers.jsonl` и `test_answers_base.jsonl`. Для сравнения с сохранёнными ответами укажите другой путь в `--output`.

```bash
python predict.py --adapter bye-tranquility/qwen3.5-0.8b-tools-lora16 --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

### Оценка на dev

```bash
python predict.py --adapter bye-tranquility/qwen3.5-0.8b-tools-lora16 --input data/dev.jsonl --output runs/dev_lora16.jsonl
python score.py --pred runs/dev_lora16.jsonl --ref data/dev.jsonl --errors runs/errors.jsonl
```

### Обучение

Для запуска лучшей версии:
```bash
python train.py --mode experiment --variant lora16 --micro-batch-size 1 --seed 42
```

Для остальных вариантов:
```bash
python train.py --mode baselines
python train.py --mode experiment --variant lora8 --micro-batch-size 1 --seed 42
python train.py --mode experiment --variant attn16 --micro-batch-size 1 --seed 42
python train.py --mode experiment --variant qlora16 --micro-batch-size 1 --seed 42
```

Для T4 в командах указан микробатч 1. Замеры для `attn16` и `qlora16` проводились с микробатчем 4.
