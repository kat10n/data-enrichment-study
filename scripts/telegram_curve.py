"""Recalculate train/validation F1 at increasing sample sizes, without reading test results."""
from collections import Counter
from random import Random

from train_telegram import (ROOT, SEED, evaluate, fit_model, read_jsonl, sample_matched,
                            training_sets, write_json)


def main():
    data = ROOT / 'artifacts/study_data_3000/texts'
    base = read_jsonl(data / 'base.jsonl')
    train = [r for r in base if r['split'] == 'train']
    validation = [r for r in base if r['split'] == 'val']
    manual = read_jsonl(data / 'manual.jsonl')
    synthetic = read_jsonl(data / 'synthetic.jsonl')
    control = sample_matched(synthetic, Counter(r['label'] for r in manual), Random(SEED))

    # Nested subsets, with a common base and constant source proportions per variant.
    def portion(rows, percent):
        rng = Random(SEED)
        selected = set()
        for label in (0, 1):
            indices = [i for i, row in enumerate(rows) if row['label'] == label]
            rng.shuffle(indices)
            selected.update(indices[:round(len(indices) * percent / 100)])
        return [row for i, row in enumerate(rows) if i in selected]

    curve = []
    for percent in (25, 50, 75, 100):
        real, hand, generated, matched = [portion(rows, percent) for rows in
                                          (train, manual, synthetic, control)]
        cases = training_sets(real, hand, generated)
        cases['base_synthetic_matched_volume'] = real + matched
        for key, rows in cases.items():
            model, _ = fit_model(rows)
            curve.append(dict(variant=key, percent=percent, n=len(rows),
                              train_f1=evaluate(model, real)[0]['spam_f1'],
                              val_f1=evaluate(model, validation)[0]['spam_f1']))
    write_json(ROOT / 'artifacts/telegram_training/learning_curve.json', curve)


if __name__ == '__main__':
    main()
