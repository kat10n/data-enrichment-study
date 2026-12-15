"""Общие настройки, форматы данных и пять вариантов эксперимента."""
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'artifacts/study_data_3000_v2'
SEED = 42


def training_sets(train, manual, synthetic, control):
    """Контроль повторяет размер и баланс классов ручного пополнения."""
    return {
        'base': train,
        'base_manual': train + manual,
        'base_synthetic': train + synthetic,
        'base_both': train + manual + synthetic,
        'base_synthetic_matched_volume': train + control,
    }


def normalise_text(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub('[\u200b-\u200d\ufeff]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    with path.open(encoding='utf-8') as rows:
        return [json.loads(line) for line in rows if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
