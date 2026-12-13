import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve, auc,
                             confusion_matrix, matthews_corrcoef, f1_score)
from ..data.events import NAMES


def thresholds(y, p):
    out = []
    for a, b in zip(y.T, p.T):
        pre, rec, cuts = precision_recall_curve(a, b) if a.sum() else (None, None, [])
        if not len(cuts):
            out.append(0.5)
        else:
            f = 2*pre*rec/(pre+rec+1e-12)
            out.append(float(cuts[f[:-1].argmax()]))
    return np.asarray(out)


def ap(y, p):
    return np.array([average_precision_score(a, b) if a.any() else np.nan
                     for a, b in zip(y.T, p.T)])


def score(y, p, threshold, minutes):
    pred = p >= threshold
    out = {}
    for label, a, b, c in zip(NAMES, y.T, p.T, pred.T):
        tn, fp, fn, tp = map(int, confusion_matrix(a, c, labels=[0, 1]).ravel())
        cal = []
        for i in range(10):
            sel = np.minimum((b*10).astype(int), 9) == i
            if sel.any():
                cal.append([int(sel.sum()), float(b[sel].mean()), float(a[sel].mean())])
        metrics = dict(precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                       f1=2*tp/max(1, 2*tp+fp+fn), confusion=[[tn, fp], [fn, tp]],
                       balanced_accuracy=(tp/max(1, tp+fn)+tn/max(1, tn+fp))/2 if 0 < a.sum() < len(a) else None,
                       mcc=float(matthews_corrcoef(a, c)) if 0 < a.sum() < len(a) else None,
                       false_alarms_min=fp/minutes, brier=float(((a-b)**2).mean()),
                       calibration=cal, ece=sum(n*abs(u-v) for n,u,v in cal)/len(a))
        if a.any():
            pr, re, _ = precision_recall_curve(a, b)
            metrics.update(ap=float(average_precision_score(a, b)), auprc=float(auc(re, pr)),
                           recall_at_p50=float(re[pr >= 0.5].max()))
        out[label] = metrics
    values = ap(y, p)
    return dict(labels=out, macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
                weighted_f1=float(f1_score(y, pred, average="weighted", zero_division=0)),
                rare_ap=float(values[2:].mean()) if np.isfinite(values[2:]).all() else None,
                macro_ap=float(values.mean()) if np.isfinite(values).all() else None)


def timing(items, tables, predictions, hz, horizon):
    """Greedy chronological one-to-one alarm matching within the forecast interval."""
    out = {}
    for k, label in enumerate(NAMES):
        leads, actual = [], 0
        alarms = int(predictions[:, k].sum())
        for i, table in enumerate(tables):
            cuts = np.array([t for j,t in items if j == i])
            positive = [t for (j,t), alarm in zip(items, predictions[:, k]) if j == i and alarm]
            end = round(hz*horizon/1000)
            possible = np.zeros(len(table), dtype=bool)
            for t in cuts:
                possible[t:t+end] = True
            events = list(np.flatnonzero(possible & (table[:, k] > 0)))
            actual += len(events)
            for t in positive:
                while events and events[0] < t:
                    events.pop(0)
                if events and events[0] < t+end:
                    leads.append((events.pop(0)-t)*1000/hz)
        out[label] = dict(matches=len(leads), events=actual, alarms=alarms,
                          f1=2*len(leads)/max(1, alarms+actual),
                          lead_ms=float(np.mean(leads)) if leads else None,
                          midpoint_mae_ms=float(np.mean(np.abs(np.array(leads)-horizon/2))) if leads else None)
    return out
