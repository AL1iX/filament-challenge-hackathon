"""Audit record membership and reproduce the descriptive fixed-prediction comparison."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import io
from itertools import product
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pixels(folder, ids):
    import tifffile
    index = read(folder/"index.csv")
    require(len(index) == len(ids) and {r["id"] for r in index} == ids, "Dataset ID mismatch")
    require(len({int(r["seed"]) for r in index}) == len(ids), "Repeated seed")
    seen = {}
    for name in sorted(ids):
        with zipfile.ZipFile(folder/(name+".zip")) as z:
            frames = tifffile.imread(io.BytesIO(z.read(name+"/stack.tif")))
        require(frames.shape == (30, 512, 512), f"Unexpected shape in {name}")
        for t, frame in enumerate(frames):
            key = hashlib.sha256(frame.tobytes()).digest()
            require(key not in seen, f"Repeated pixels: {seen.get(key)} and {(name,t)}")
            seen[key] = (name,t)
    print("Distinct seeds:", len(index), "distinct decoded frames:", len(seen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Optional directory with index.csv and all 72 ZIPs")
    args = parser.parse_args()
    split = read(HERE.parent/"configs/synthetic_split.csv")
    ids = {r["id"] for r in split}
    require(len(ids) == len(split) == 72, "Repeated or missing ID")
    require(Counter(r["split"] for r in split) == dict(development=45, validation=9, test=18),
            "Unexpected split sizes")
    if args.data:
        pixels(args.data, ids)

    # Store numerator and denominator separately for exact micro-F1 comparisons.
    counts = {}
    groups = {}
    cells = defaultdict(list)
    for group in ("validation","test"):
        names = {r["id"] for r in split if r["split"] == group}
        rows = read(HERE/(group+"_records.csv"))
        require(len(rows) == len(names) and {r["record"] for r in rows} == names, group)
        groups[group] = names
        for r in rows:
            require(float(r["radius"]) == 3, "Wrong matching radius")
            tp,fp,fn = (int(r[k]) for k in ("tp","fp","fn"))
            counts[r["record"]] = (2*tp,2*tp+fp+fn)
        for r in split:
            if r["id"] in names:
                cells[r["cell_density"],r["cell_snr"]].append(r["id"])

    def totals(names):
        return tuple(sum(values) for values in zip(*(counts[n] for n in names)))

    for group,names in groups.items():
        macro = sum(Fraction(*counts[n]) for n in names)/len(names)
        print(group, "micro %.6f macro %.6f" % (Fraction(*totals(names)),macro))
    v = groups["validation"]
    print("Validation excluding S0055: %.6f" % Fraction(*totals(v-{"S0055"})))
    require(len(cells)==9 and all(len(c)==3 and len(v.intersection(c))==1 for c in cells.values()),
            "Expected one validation and two test records per stratum")
    a,b = totals(counts)

    def difference(names):
        x,y = totals(names)
        return Fraction(a-x,b-y) - Fraction(x,y)

    observed = difference(v)
    exceed = total = 0
    for sample in product(*cells.values()):
        total += 1
        exceed += difference(sample) >= observed
    print("Observed test minus validation: %.4f pp" % (100*observed))
    print("At least the observed gap: %d / %d (%.4f%%)" % (exceed,total,100*exceed/total))


if __name__ == "__main__":
    main()
