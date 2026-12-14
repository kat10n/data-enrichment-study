"""Compare Telegram Spam training sets on a holdout or grouped folds."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random
import re
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pyarrow.parquet as pq
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from prepare_data import ROOT, SEED, normalise_text, write_json

VECTOR_CONFIG = dict(
    analyzer='char_wb', ngram_range=(3, 5), min_df=2, max_features=40_000,
    sublinear_tf=True,
)
MODEL_CONFIG = dict(solver='lbfgs', max_iter=1000, random_state=SEED)
THRESHOLD = 0.5


def read_jsonl(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle]


def evaluate(model, rows):
    texts = [row['text'] for row in rows]
    labels = [row['label'] for row in rows]
    scores = model.predict_proba(texts)[:, 1]
    predicted = scores > THRESHOLD
    return {
        'spam_precision': precision_score(labels, predicted, zero_division=0),
        'spam_recall': recall_score(labels, predicted, zero_division=0),
        'spam_f1': f1_score(labels, predicted, zero_division=0),
        'macro_f1': f1_score(labels, predicted, average='macro', zero_division=0),
        'average_precision': average_precision_score(labels, scores),
        'roc_auc': roc_auc_score(labels, scores),
        'confusion_matrix_labels_0_1': confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }, predicted


def fit_model(rows):
    model = make_pipeline(TfidfVectorizer(**VECTOR_CONFIG), LogisticRegression(**MODEL_CONFIG))
    start = perf_counter()
    model.fit([row['text'] for row in rows], [row['label'] for row in rows])
    return model, perf_counter() - start


def training_sets(train, manual, synthetic):
    return {
        'base': train,
        'base_manual': train + manual,
        'base_synthetic': train + synthetic,
        'base_both': train + manual + synthetic,
    }


def sample_matched(synthetic, class_counts, rng):
    return [row for label, size in sorted(class_counts.items())
            for row in rng.sample([sample for sample in synthetic if sample['label'] == label], size)]


def noisy_text(text, rng):
    def add_typo(match):
        word = match.group()
        positions = [i for i in range(1, len(word) - 2) if word[i] != word[i + 1]]
        if not positions or rng.random() >= 0.10:
            return word
        i = rng.choice(positions)
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]

    return re.sub(r'[А-Яа-яЁё]{4,}', add_typo, text)


def grouped_bootstrap(group_confusions, variant_names):
    counts = np.array([group_confusions[group] for group in sorted(group_confusions)])
    rng = np.random.default_rng(SEED)
    bootstrap = []
    for _ in range(40):
        sample = rng.integers(len(counts), size=(50, len(counts)))
        totals = counts[sample].sum(axis=1)
        tp, fp, fn = totals[..., 0], totals[..., 1], totals[..., 2]
        denominator = 2 * tp + fp + fn
        bootstrap.append(np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float),
                                   where=denominator != 0))
    scores = np.concatenate(bootstrap)
    comparisons = [
        (name, 'base') for name in variant_names if name != 'base'
    ] + [('base_synthetic_matched_volume', 'base_manual')]
    return {
        f'{later}_minus_{earlier}': np.quantile(
            scores[:, variant_names.index(later)] - scores[:, variant_names.index(earlier)],
            [0.025, 0.975],
        ).tolist()
        for later, earlier in comparisons
    }


def run_grouped_cv(stage, report, base, manual, synthetic, folds):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    labels = np.array([row['label'] for row in base])
    groups = [row['template_group'] for row in base]
    class_counts = Counter(row['label'] for row in manual)
    fold_ids = []
    measurements = {}
    group_confusions = {}
    for fold, (train_ids, eval_ids) in enumerate(splitter.split(labels, labels, groups), 1):
        train = [base[i] for i in train_ids]
        evaluation = [base[i] for i in eval_ids]
        if set(labels[eval_ids]) != {0, 1} or set(labels[train_ids]) != {0, 1}:
            raise ValueError(f'Fold {fold} must contain both classes in train and evaluation')
        rng = Random(SEED + fold)
        control = sample_matched(synthetic, class_counts, rng)
        variants = training_sets(train, manual, synthetic)
        variants['base_synthetic_matched_volume'] = train + control
        noise_rng = Random(SEED + fold)
        noisy = [dict(row, text=noisy_text(row['text'], noise_rng)) for row in evaluation]
        fold_ids.append({
            'fold': fold,
            'base_train': [row['sample_id'] for row in train],
            'base_eval': [row['sample_id'] for row in evaluation],
            'matched_synthetic': [row['sample_id'] for row in control],
        })
        for i, (name, rows) in enumerate(variants.items()):
            model, elapsed = fit_model(rows)
            clean, predicted = evaluate(model, evaluation)
            noisy_metrics, _ = evaluate(model, noisy)
            measurements.setdefault(name, []).append({
                'fold': fold, 'train_rows': len(rows), 'eval_rows': len(evaluation),
                'fit_seconds': elapsed, 'clean': clean, 'noisy': noisy_metrics,
                'spam_f1_drop': clean['spam_f1'] - noisy_metrics['spam_f1'],
            })
            for row, prediction in zip(evaluation, predicted, strict=True):
                label = row['label']
                confusion = group_confusions.setdefault(
                    row['template_group'], np.zeros((len(variants), 3), dtype=np.int32),
                )
                confusion[i] += (label and prediction, not label and prediction, label and not prediction)
        print(f'Fold {fold}/{folds}: {len(train)} base train, {len(evaluation)} evaluation', flush=True)
    report.update({
        'run_type': 'grouped_cv_pilot',
        'evaluation': 'StratifiedGroupKFold within base train, group template_group',
        'eval_sizes': [len(fold['base_eval']) for fold in fold_ids],
        'noise': 'Swap two distinct neighboring internal Cyrillic letters with probability 0.1 per word of length >= 4',
        'matched_volume_by_label': dict(class_counts),
        'manual_ids': [row['sample_id'] for row in manual],
        'synthetic_ids': [row['sample_id'] for row in synthetic],
        'folds': measurements,
        'variants': {
            name: {
                'spam_f1_mean': mean(m['clean']['spam_f1'] for m in results),
                'spam_f1_sd': stdev(m['clean']['spam_f1'] for m in results),
                'spam_f1_drop_mean': mean(m['spam_f1_drop'] for m in results),
                'mean_fit_seconds': mean(m['fit_seconds'] for m in results),
            }
            for name, results in measurements.items()
        },
        'clean_oof_spam_f1_delta_group_bootstrap_95_ci': grouped_bootstrap(
            group_confusions, list(measurements),
        ),
    })
    write_json(stage / 'fold_ids.json', fold_ids)


def check_inputs(splits, manual, synthetic):
    memberships = {}
    for split, rows in splits.items():
        if Counter(row['label'] for row in rows).keys() != {0, 1}:
            raise ValueError(f'Split {split} must contain both classes')
        for row in rows:
            group = row['template_group']
            if not group or memberships.setdefault(group, split) != split:
                raise ValueError(f'Invalid or shared template group: {group}')
    seen_texts = set()
    seen_ids = set()
    for row in [*splits['train'], *splits['val'], *splits['test'], *manual, *synthetic]:
        sample_id = row['sample_id']
        key = normalise_text(row['text'])
        if not key or key in seen_texts:
            raise ValueError(f'Empty or duplicate normalized text: {sample_id}')
        if sample_id in seen_ids:
            raise ValueError(f'Duplicate sample ID: {sample_id}')
        if row['label'] not in (0, 1):
            raise ValueError(f'Invalid label: {sample_id}')
        seen_texts.add(key)
        seen_ids.add(sample_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/telegram_training/pilot')
    parser.add_argument('--folds', choices=(5, 10), type=int, help='Run grouped cross-validation on base train')
    parser.add_argument('--study-data', type=Path,
                        help='Use the text splits produced by build_study_data.py')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output directory already exists: {args.output}')
    data = ROOT / 'data'
    inputs = {
        'base': data / 'processed/telegram.parquet',
        'manual': data / 'real/final/texts.jsonl',
        'synthetic': data / 'synthetic/telegram/batch_200_general/messages.parquet',
    }
    if args.study_data:
        inputs = {name: args.study_data / 'texts' / f'{name}.jsonl' for name in inputs}
        base = read_jsonl(inputs['base'])
        synthetic = read_jsonl(inputs['synthetic'])
    else:
        base = pq.read_table(
            inputs['base'], columns=['sample_id', 'text', 'label', 'template_group', 'split'],
        ).to_pylist()
        synthetic = pq.read_table(
            inputs['synthetic'], columns=['sample_id', 'text', 'label', 'split'],
        ).to_pylist()
    manual = read_jsonl(inputs['manual'])
    manual = [dict(row, label=row['label_id']) for row in manual]
    if any(row['split'] != 'train' for row in synthetic):
        raise ValueError('Synthetic rows must belong to train')
    splits = {name: [row for row in base if row['split'] == name] for name in ('train', 'val', 'test')}
    if sum(map(len, splits.values())) != len(base):
        raise ValueError('Unknown split in the base dataset')
    check_inputs(splits, manual, synthetic)
    train = splits['train']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        'run_type': 'study' if args.study_data else 'pilot',
        'algorithm': 'TF-IDF and logistic regression',
        'seed': SEED,
        'scikit_learn_version': sklearn.__version__,
        'vectorizer_params': VECTOR_CONFIG,
        'classifier_params': MODEL_CONFIG,
        'spam_threshold': THRESHOLD,
        'input_sha256': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()},
        'eval_sizes': {split: len(splits[split]) for split in ('val', 'test')},
        'variants': {},
    }
    with TemporaryDirectory(dir=args.output.parent) as temp_dir:
        stage = Path(temp_dir) / 'run'
        stage.mkdir()
        if args.folds:
            run_grouped_cv(stage, report, train, manual, synthetic, args.folds)
            if args.study_data:
                report['run_type'] = 'grouped_cv_study'
            write_json(stage / 'metrics.json', report)
            stage.rename(args.output)
            return
        variants = training_sets(train, manual, synthetic)
        if args.study_data:
            class_counts = Counter(row['label'] for row in manual)
            control = sample_matched(synthetic, class_counts, Random(SEED))
            variants['base_synthetic_matched_volume'] = train + control
            rng = Random(SEED)
            noisy = [dict(row, text=noisy_text(row['text'], rng)) for row in splits['test']]
            report['matched_volume_by_label'] = dict(class_counts)
            report['matched_synthetic_ids'] = [row['sample_id'] for row in control]
        for name, rows in variants.items():
            model, elapsed = fit_model(rows)
            result = {
                'train_size': len(rows),
                'train_by_label': dict(sorted(Counter(row['label'] for row in rows).items())),
                'fit_seconds': elapsed,
                **{split: evaluate(model, splits[split])[0] for split in ('val', 'test')},
            }
            if args.study_data:
                result['noisy_test'] = evaluate(model, noisy)[0]
            joblib.dump(model, stage / f'{name}.joblib', compress=3)
            report['variants'][name] = result
            print(f'{name}: n={len(rows)}, test spam F1={result["test"]["spam_f1"]:.4f}, '
                  f'test macro F1={result["test"]["macro_f1"]:.4f}, fit={elapsed:.1f}s', flush=True)
        write_json(stage / 'metrics.json', report)
        stage.rename(args.output)


if __name__ == '__main__':
    main()
