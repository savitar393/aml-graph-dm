"""Compare causal history models on the original GraphSAGE holdout (CPU)."""

import argparse
from copy import deepcopy
import csv as csv_format
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.temporal_history import history_features

BASELINE_SHA256 = 'b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040'
BASELINE_SPLIT = (3_046_861, 4_062_463)
MLP_DEFAULT = dict(hidden_layer_sizes=(128, 64), batch_size=512, learning_rate_init=.001,
                   alpha=.0001, positive_weight=10.)
MLP_TRIALS = (
    {}, {'hidden_layer_sizes': (64, 32)}, {'hidden_layer_sizes': (256, 128)},
    {'learning_rate_init': .0005}, {'learning_rate_init': .002}, {'batch_size': 256},
    {'alpha': .001}, {'positive_weight': 3.}, {'positive_weight': 1.},
    {'hidden_layer_sizes': (256, 128), 'positive_weight': 3.},
    {'hidden_layer_sizes': (128, 64, 32), 'positive_weight': 3., 'learning_rate_init': .002},
    {'hidden_layer_sizes': (256, 128), 'positive_weight': 3., 'batch_size': 256},
)


def encode_pair(first, second):
    combined = pa.concat_arrays([first.array.__arrow_array__().combine_chunks(),
                                 second.array.__arrow_array__().combine_chunks()])
    return np.split(pc.dictionary_encode(combined).indices.to_numpy(), 2)


def load(csv):
    cats = ['Payment Currency', 'Receiving Currency', 'Payment Format']
    ids = ['From Bank', 'Account', 'To Bank', 'Account.1']
    amounts = ['Amount Paid', 'Amount Received']
    # The Arrow CSV reader must not infer account IDs as integers (leading zeros matter).
    types = {col: pa.string() for col in cats + ids + ['Timestamp']}
    with csv.open(newline='', encoding='utf-8-sig') as handle:
        names = next(csv_format.reader(handle))
    if names.count('Account') == 2:
        names[len(names) - 1 - names[::-1].index('Account')] = 'Account.1'
    frame = pa_csv.read_csv(csv, read_options=pa_csv.ReadOptions(skip_rows=1, column_names=names),
                            convert_options=pa_csv.ConvertOptions(column_types=types)).to_pandas(types_mapper=pd.ArrowDtype)
    frame['Timestamp'] = pd.to_datetime(frame['Timestamp'], format='%Y/%m/%d %H:%M')
    frame = frame.sort_values('Timestamp', kind='stable', ignore_index=True)
    if (frame[ids + amounts + ['Timestamp', 'Is Laundering']].isna().any().any()
            or not frame['Is Laundering'].isin([0, 1]).all()):
        raise ValueError('invalid required value in CSV')
    for col in cats + ids:
        frame[col] = frame[col].str.strip()
    if frame[ids].eq('').any().any():
        raise ValueError('empty account or bank ID')
    for col in cats:
        frame[col] = frame[col].fillna('__MISSING__').replace('', '__MISSING__')

    minute = frame['Timestamp'].to_numpy(dtype='datetime64[m]').astype(np.int64)
    train_end, val_end = (int(np.searchsorted(minute, minute[int(f * len(frame))])) for f in (.6, .8))
    y = frame['Is Laundering'].to_numpy(dtype=np.uint8)
    if any(np.unique(part).size != 2 for part in np.split(y, [train_end, val_end])):
        raise ValueError('every split must contain both classes')
    pos, neg = (np.flatnonzero(y[:train_end] == label) for label in (1, 0))
    rng = np.random.default_rng(42)
    fit = np.sort(np.r_[pos, rng.choice(neg, min(len(neg), 100 * len(pos)), replace=False)])

    src, dst = encode_pair(frame[ids[0]] + ':' + frame[ids[1]], frame[ids[2]] + ':' + frame[ids[3]])
    pay_ccy, recv_ccy = encode_pair(frame[cats[0]], frame[cats[1]])
    paid, received = (frame[col].to_numpy(dtype=np.float64) for col in amounts)
    if not np.isfinite(paid).all() or not np.isfinite(received).all():
        raise ValueError('invalid amount in CSV')
    print('Building strict-past features...', flush=True)
    history, history_names = history_features(minute, src, dst, paid, received, pay_ccy, recv_ccy)
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
    encoder.fit(frame[cats].iloc[fit])
    columns = ['signed_log_paid', 'signed_log_received', 'hour_sin', 'hour_cos', 'cross_bank', 'cross_currency']
    names = columns + list(encoder.get_feature_names_out()) + history_names
    x = np.empty((len(y), len(names)), dtype=np.float32)
    for start in range(0, len(y), 100_000):
        sl = slice(start, start + 100_000)
        hour = (minute[sl] % 1_440) * (2 * np.pi / 1_440)
        x[sl, :6] = np.column_stack((np.sign(paid[sl]) * np.log1p(np.abs(paid[sl])),
                                     np.sign(received[sl]) * np.log1p(np.abs(received[sl])),
                                     np.sin(hour), np.cos(hour), frame[ids[0]].iloc[sl] != frame[ids[2]].iloc[sl],
                                     pay_ccy[sl] != recv_ccy[sl]))
        x[sl, 6:-len(history_names)] = encoder.transform(frame[cats].iloc[sl])
        x[sl, -len(history_names):] = history[sl]
    return x, y, fit, train_end, val_end


def fit_mlp(x_train, y_train, x_val, y_val, *, params=None, log_epochs=True):
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    options = MLP_DEFAULT | (params or {})
    weight = options.pop('positive_weight')
    model = MLPClassifier(**options, random_state=42)
    weights = np.where(y_train == 1, weight, 1.)

    def scores(net, x):
        return np.concatenate([net.predict_proba(scaler.transform(x[i:i + 32768]))[:, 1]
                               for i in range(0, len(x), 32768)])

    best_ap, best_epoch, best = -1, 0, None
    for epoch in range(1, 21):
        model.partial_fit(x_train, y_train, classes=[0, 1], sample_weight=weights)
        ap = average_precision_score(y_val, scores(model, x_val))
        if log_epochs:
            print(f'MLP epoch {epoch}: validation AP {ap:.5f}', flush=True)
        if ap > best_ap:
            best_ap, best_epoch, best = ap, epoch, deepcopy(model)
        elif epoch - best_epoch >= 4:
            break
    return lambda x: scores(best, x), best_ap, best_epoch


def tune_mlp(x_train, y_train, x_val, y_val, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    best, best_ap, best_record = None, -1., None
    for trial, overrides in enumerate(MLP_TRIALS):
        params = MLP_DEFAULT | overrides
        predict, ap, epoch = fit_mlp(x_train, y_train, x_val, y_val, params=params, log_epochs=False)
        record = dict(trial=trial, validation_ap=ap, best_epoch=epoch, **params)
        records.append(record)
        pd.DataFrame(records).to_csv(output.with_name('mlp_trials.csv'), index=False)
        if ap > best_ap:
            best, best_ap, best_record = predict, ap, record
        print(f'MLP trial {trial + 1}/{len(MLP_TRIALS)}: validation AP {ap:.5f} (epoch {epoch})', flush=True)
    return best, best_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=Path('data/raw/HI-Small_Trans.csv'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--tune-mlp', action='store_true', help='Tune the MLP only using validation AP')
    args = parser.parse_args()
    output = args.output or Path('results/temporal_history') / ('mlp_tuned/test_metrics.csv' if args.tune_mlp else 'test_metrics.csv')
    with args.csv.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != BASELINE_SHA256:
            raise ValueError('CSV differs from the original GraphSAGE benchmark')
    x, y, fit, train_end, val_end = load(args.csv)
    if (train_end, val_end) != BASELINE_SPLIT:
        raise ValueError('split differs from the original GraphSAGE benchmark')
    x_train, y_train = x[fit], y[fit]
    x_val, y_val = x[train_end:val_end], y[train_end:val_end]
    with threadpool_limits(limits=4, user_api='blas'):
        if args.tune_mlp:
            mlp, best_trial = tune_mlp(x_train, y_train, x_val, y_val, output)
            predictors = {'Tuned MLP + temporal history': mlp}
        else:
            from lightgbm import LGBMClassifier

            gbm = LGBMClassifier(n_estimators=400, learning_rate=.05, num_leaves=31,
                                 random_state=42, n_jobs=4, verbosity=-1)
            gbm.fit(x_train, y_train)
            trees = max((100, 200, 300, 400), key=lambda n: average_precision_score(
                y_val, gbm.booster_.predict(x_val, num_iteration=n)))
            mlp, _, _ = fit_mlp(x_train, y_train, x_val, y_val)
            predictors = {'MLP + temporal history': mlp,
                          'LightGBM + temporal history': lambda rows: gbm.booster_.predict(rows, num_iteration=trees)}
        selected = {}
        for name, predict in predictors.items():
            val_scores = predict(x_val)
            p, r, thresholds = precision_recall_curve(y_val, val_scores)
            f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
            selected[name] = (float(thresholds[np.argmax(f1)]), average_precision_score(y_val, val_scores))

        if args.tune_mlp:
            threshold, _ = selected['Tuned MLP + temporal history']
            locked = dict(best_trial, validation_threshold=threshold, seed=42, csv_sha256=BASELINE_SHA256,
                          train_end=train_end, validation_end=val_end)
            output.with_name('best_mlp.json').write_text(json.dumps(locked, indent=2) + '\n', encoding='utf-8')

        y_test = y[val_end:]
        rows = []
        for name, predict in predictors.items():
            threshold, val_ap = selected[name]
            scores = predict(x[val_end:])
            alert = scores >= threshold
            p, r, f1, _ = precision_recall_fscore_support(y_test, alert, average='binary', zero_division=0)
            top = np.argsort(-scores, kind='stable')[:100]
            rows.append(dict(model=name, validation_ap=val_ap, test_ap=average_precision_score(y_test, scores),
                             precision_at_100=y_test[top].mean(), top_k=len(top), precision=p, recall=r, f1=f1,
                             alert_count=int(alert.sum()), validation_threshold=threshold, test_prevalence=y_test.mean()))
    results = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    print(results.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
