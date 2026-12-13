"""Split recordings before making windows. Use components for recurring identities."""

import hashlib
import random
from collections import defaultdict


def components(records, unit):
    if unit not in {"participant", "dyad", "conversation"}:
        raise ValueError(unit)
    roots = {}
    def root(x):
        roots.setdefault(x, x)
        while roots[x] != x:
            roots[x] = roots[roots[x]]
            x = roots[x]
        return x

    for r in records:
        a, b = sorted(r["people"])
        if not a or not b or a == b:
            raise ValueError("Invalid participant pair")
        if unit == "participant":
            roots[root(b)] = root(a)
    groups = defaultdict(list)
    for r in records:
        dyad = tuple(sorted(r["people"]))
        key = {"participant": root(dyad[0]), "dyad": dyad, "conversation": r["id"]}[unit]
        groups[str(key)].append(r)
    return groups


def split(records, unit="participant", seed=814, train_only=()):
    grouped = components(records, unit)
    keys = sorted(grouped)
    if len(keys) < 3:
        raise ValueError("Need at least three independent groups")
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda key: any(r["id"] in train_only for r in grouped[key]))
    count = max(1, round(0.15*len(keys)))
    if any(r["id"] in train_only for k in keys[:2*count] for r in grouped[k]):
        raise ValueError("Insufficient fresh evaluation groups")
    out = []
    for i, key in enumerate(keys):
        part = "test" if i < count else "val" if i < count*2 else "train"
        for r in grouped[key]:
            out.append(dict(r, part=part, group=hashlib.sha256(key.encode()).hexdigest()[:16]))
    validate_split(out, unit)
    return out


def validate_split(records, unit):
    seen, shared = set(), {}
    for r in records:
        for key in [r["id"], *r.get("ids", []), *r.get("hashes", [])]:
            if key in seen:
                raise ValueError("Repeated recording or duplicate content")
            seen.add(key)
        check = [] if unit == "conversation" else [tuple(sorted(r["people"]))]
        if unit == "participant":
            check.extend(r["people"])
        for key in check + [r["group"]]:
            if shared.setdefault(key, r["part"]) != r["part"]:
                raise ValueError("Contamination across partitions")
