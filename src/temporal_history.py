"""Label-free transaction features available strictly before the alert minute."""

import numpy as np

WINDOWS = (60, 1_440, 10_080)


def history_features(minutes, src, dst, paid, received, pay_currency, recv_currency):
    minutes = np.asarray(minutes, dtype=np.int64)
    if not len(minutes) or np.any(minutes[1:] < minutes[:-1]):
        raise ValueError('history requires nonempty, time-sorted transactions')
    minutes = minutes - minutes[0]
    span = int(minutes[-1]) + 1
    src, dst, pay_currency, recv_currency = (
        np.asarray(value, dtype=np.int64) for value in (src, dst, pay_currency, recv_currency)
    )
    nodes = int(max(src.max(), dst.max())) + 1
    currencies = int(max(pay_currency.max(), recv_currency.max())) + 1
    if min(src.min(), dst.min(), pay_currency.min(), recv_currency.min()) < 0:
        raise ValueError('account and currency codes must be nonnegative')
    if nodes * max(nodes, currencies) * span > np.iinfo(np.int64).max:
        raise ValueError('history lookup key exceeds int64 range')

    names = []
    features = np.empty((len(minutes), 26), dtype=np.float32)

    def add(name, values):
        features[:, len(names)] = values
        names.append(name)

    def lookup(groups, queries, prefix, windows=(), amounts=None, current=None, recency=True):
        # Stable ties retain the source row order; left bounds exclude the entire current minute.
        keys = groups * span + minutes
        order = np.argsort(keys, kind='stable')
        keys = keys[order]
        for group, name in queries:
            base = group * span
            end = np.searchsorted(keys, base + minutes)
            for window in windows:
                start = np.searchsorted(keys, base + np.maximum(0, minutes - window))
                add(f'{name}_{prefix}_log_count_{window}m', np.log1p(end - start))
            if recency or amounts is not None:
                prior = np.maximum(end - 1, 0)
                valid = (end > 0) & (keys[prior] >= base)
                if recency:
                    age = minutes - (keys[prior] - base)
                    add(f'{name}_{prefix}_log_age', np.log1p(np.where(valid, age, 0)))
                if amounts is not None:
                    gap = np.abs(current - amounts[order[prior]])
                    add(f'{name}_{prefix}_amount_gap', np.where(valid, gap, -1))

    sides = ((src, 'sender'), (dst, 'receiver'))
    lookup(src, sides, 'out', WINDOWS)
    lookup(dst, sides, 'in', WINDOWS)
    pair = src * nodes + dst
    lookup(pair, ((pair, 'direct'), (dst * nodes + src, 'reverse')), 'pair', (60, 1_440))
    paid, received = (np.sign(a) * np.log1p(np.abs(a)) for a in (paid, received))
    lookup(dst * currencies + recv_currency, ((src * currencies + pay_currency, 'sender'),),
           'prior_receipt', amounts=received, current=paid)
    lookup(src * currencies + pay_currency, ((dst * currencies + recv_currency, 'receiver'),),
           'prior_payment', amounts=paid, current=received)
    assert len(names) == features.shape[1]
    return features, names
