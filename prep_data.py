"""Offline, run once before the talk: CLINC150 -> data/router.npz

Get data_full.json from the CLINC150 repo (github.com/clinc/oos-eval, data/ folder).
Each split is a list of [text, intent] pairs; out-of-scope rows live in oos_* splits.

We keep the 15 "utility" intents (they read like agent tools) plus out-of-scope,
which plays the role of "no tool fits, hand back to the LLM".

    python prep_data.py --src data_full.json
"""
import argparse
import json

import numpy as np

from featurize import N_FEATURES, featurize

TOOLS = [
    "alarm", "calculator", "date", "definition", "find_phone",
    "flip_coin", "make_call", "measurement_conversion", "roll_dice",
    "share_location", "spelling", "text", "time", "timer", "weather",
]
OOS = "oos"
LABELS = TOOLS + [OOS]               # class index = position in this list


def rows_for(data, split, oos_cap, rng):
    in_scope = [(t, l) for t, l in data[split] if l in TOOLS]
    oos = [(t, OOS) for t, _ in data[f"oos_{split}"]]
    if oos_cap is not None and len(oos) > oos_cap:
        # full CLINC test has 1000 oos rows; cap so they don't swamp accuracy
        keep = rng.choice(len(oos), oos_cap, replace=False)
        oos = [oos[i] for i in sorted(keep)]
    return in_scope + oos


def to_arrays(rows):
    texts = [t for t, _ in rows]
    y = np.array([LABELS.index(l) for _, l in rows], dtype=np.int32)
    return featurize(texts), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data_full.json")
    ap.add_argument("--out", default="data/router.npz")
    ap.add_argument("--oos-test-cap", type=int, default=150)
    args = ap.parse_args()

    with open(args.src) as f:
        data = json.load(f)

    # Fail loudly if an intent name is misspelled or missing.
    found = {l for _, l in data["train"]}
    missing = [t for t in TOOLS if t not in found]
    assert not missing, f"intents not in dataset: {missing}"

    rng = np.random.default_rng(0)
    train = rows_for(data, "train", None, rng) + rows_for(data, "val", None, rng)
    test = rows_for(data, "test", args.oos_test_cap, rng)

    X_train, y_train = to_arrays(train)
    X_test, y_test = to_arrays(test)
    np.savez_compressed(
        args.out,
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        labels=np.array(LABELS),      # unicode array: loads without pickle
    )
    print(f"train {X_train.shape}  test {X_test.shape}  "
          f"classes {len(LABELS)}  features {N_FEATURES}")
    print("train counts:", np.bincount(y_train, minlength=len(LABELS)))


if __name__ == "__main__":
    main()
