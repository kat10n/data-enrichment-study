"""Показать сохранённые результаты первого фолда Telegram. Повторный запуск по флагу --refit."""

import argparse
from random import Random

from study import ROOT, SEED, STUDY, read_json, read_jsonl, training_sets

NAMES = {
    'base': 'База', 'base_manual': '+ ручные', 'base_synthetic': '+ синтетика',
    'base_both': '+ оба', 'base_synthetic_matched_volume': 'Контроль объёма',
}


def refit():
    from threadpoolctl import threadpool_limits
    from train_telegram import evaluate, fit_model, noisy_text

    data = STUDY / 'texts'
    cv = ROOT / 'artifacts/telegram_training/study3000_cv5'
    fold = read_json(cv / 'fold_ids.json')[0]
    base = {r['sample_id']: r for r in read_jsonl(data / 'base.jsonl') if r['split'] == 'train'}
    train = [base[i] for i in fold['base_train']]
    check = [base[i] for i in fold['base_eval']]
    if {r['template_group'] for r in train} & {r['template_group'] for r in check}:
        raise ValueError('В обучении и проверке есть общие шаблоны')

    manual = [dict(r, label=r['label_id']) for r in read_jsonl(data / 'manual.jsonl')]
    synthetic = read_jsonl(data / 'synthetic.jsonl')
    by_id = {r['sample_id']: r for r in synthetic}
    control = [by_id[i] for i in fold['matched_synthetic']]
    variants = training_sets(train, manual, synthetic, control)
    rng = Random(SEED + fold['fold'])
    noisy = [dict(r, text=noisy_text(r['text'], rng)) for r in check]
    with threadpool_limits(limits=1):
        for key, rows in variants.items():
            model, _ = fit_model(rows)
            yield key, len(rows), evaluate(model, check)[0]['spam_f1'], evaluate(model, noisy)[0]['spam_f1']


def saved():
    folds = read_json(ROOT / 'results/telegram_cv5.json')['folds']
    for key in NAMES:
        row = folds[key][0]
        yield key, row['train_rows'], row['clean']['spam_f1'], row['noisy']['spam_f1']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true', help='Заново обучить классификаторы первого фолда')
    args = parser.parse_args()
    print('Telegram · Фолд 1 ·', 'Повторное обучение' if args.refit else 'Сохранённые результаты')
    print(f"{'Вариант':<18} {'Обучение':>9} {'F1 спама':>11} {'С опечатками':>14}")
    for key, n, clean, noisy in (refit() if args.refit else saved()):
        print(f'{NAMES[key]:<18} {n:>9} {clean:>11.2%} {noisy:>14.2%}')
