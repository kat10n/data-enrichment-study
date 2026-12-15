"""Recover L-BFGS convergence by deterministic fits with increasing iteration limits."""
import hashlib
import json
from collections import Counter
from random import Random
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from study import ROOT, SEED, STUDY, read_jsonl, training_sets, write_json
from train_telegram import evaluate, fit_model, sample_matched


def trace(rows, validation, reference):
    full, _ = fit_model(rows)
    if evaluate(full, validation)[0] != reference["val"]:
        raise ValueError("Validation scores differ from the original experiment")
    vectorizer, fitted = full[0], full[1]

    def encode(records):
        return vectorizer.transform([x["text"] for x in records]), [x["label"] for x in records]

    train_x, train_y = encode(rows)
    val_x, val_y = encode(validation)
    steps = int(fitted.n_iter_[0])
    points = []
    for step in range(1, steps + 1):
        # Starting from zero each time preserves the optimizer history up to this step.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model = clone(fitted).set_params(max_iter=step).fit(train_x, train_y)
        points.append(dict(iteration=step,
                           train_loss=log_loss(train_y, model.predict_proba(train_x)),
                           val_loss=log_loss(val_y, model.predict_proba(val_x))))
    np.testing.assert_allclose(model.coef_, fitted.coef_, atol=1e-8)
    np.testing.assert_allclose(model.intercept_, fitted.intercept_, atol=1e-8)
    return points


def main():
    data = STUDY / 'texts'
    report = json.loads((ROOT / "results/telegram.json").read_text())
    for key, digest in report["input_sha256"].items():
        if hashlib.sha256((data / f"{key}.jsonl").read_bytes()).hexdigest() != digest:
            raise ValueError(f"Different input for {key}")
    base, hand, synthetic = [read_jsonl(data / f"{k}.jsonl") for k in ("base", "manual", "synthetic")]
    train = [r for r in base if r["split"] == "train"]
    val = [r for r in base if r["split"] == "val"]
    control = sample_matched(synthetic, Counter(r["label"] for r in hand), Random(SEED))
    cases = training_sets(train, hand, synthetic, control)
    curves = {k: trace(rows, val, report["variants"][k]) for k, rows in cases.items()}
    write_json(ROOT / "results/telegram_convergence.json", curves)


if __name__ == "__main__":
    main()
