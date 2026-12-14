"""Повторить первый фолд Telegram без записи моделей и вывода личных сообщений."""

import json
from random import Random

from threadpoolctl import threadpool_limits

from train_telegram import ROOT, SEED, evaluate, fit_model, noisy_text, read_jsonl, training_sets


def main():
    data = ROOT / 'artifacts/study_data_3000/texts'
    cv = ROOT / 'artifacts/telegram_training/study3000_cv5'
    fold = json.loads((cv / 'fold_ids.json').read_text(encoding='utf-8'))[0]
    base = {r['sample_id']: r for r in read_jsonl(data / 'base.jsonl') if r['split'] == 'train'}
    train = [base[i] for i in fold['base_train']]
    check = [base[i] for i in fold['base_eval']]
    if {r['template_group'] for r in train} & {r['template_group'] for r in check}:
        raise ValueError('В обучении и проверке есть общие шаблоны')

    manual = [dict(r, label=r['label_id']) for r in read_jsonl(data / 'manual.jsonl')]
    synthetic = read_jsonl(data / 'synthetic.jsonl')
    by_id = {r['sample_id']: r for r in synthetic}
    variants = training_sets(train, manual, synthetic)
    variants['base_synthetic_matched_volume'] = train + [by_id[i] for i in fold['matched_synthetic']]
    names = {
        'base': 'База', 'base_manual': '+ ручные', 'base_synthetic': '+ синтетика',
        'base_both': '+ оба', 'base_synthetic_matched_volume': 'Контроль объёма',
    }
    rng = Random(SEED + fold['fold'])
    noisy = [dict(r, text=noisy_text(r['text'], rng)) for r in check]
    print(f"Telegram · Фолд {fold['fold']} · {len(train)} исходных для обучения · {len(check)} для проверки")
    print('Шаблоны разделены. Все варианты проверяем на одних и тех же сообщениях.')
    print(f"{'Вариант':<18} {'Обучение':>9} {'F1 спама':>11} {'С опечатками':>14}", flush=True)
    with threadpool_limits(limits=1):
        for key, rows in variants.items():
            model, _ = fit_model(rows)
            clean_score = evaluate(model, check)[0]['spam_f1']
            noisy_score = evaluate(model, noisy)[0]['spam_f1']
            print(f'{names[key]:<18} {len(rows):>9} {clean_score:>11.2%} {noisy_score:>14.2%}', flush=True)


if __name__ == '__main__':
    main()
