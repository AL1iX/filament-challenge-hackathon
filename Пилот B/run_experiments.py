"""Run Track B stages 6–12 locally. Default: audit saved results."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
from uuid import uuid4

B = Path(__file__).resolve().parent
SRC = B/"src"
BASE = B/"результаты/hard/adaptive-3"
OLD = B.parent/"Пилот A/прогоны/b-stage6"
RUNS = OLD.parent/"b-runs"
sys.path.insert(0, str(SRC))


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)


def fingerprint(fusion_source=None, pair_source=None, motion_source=None):
    digest = hashlib.sha256()
    for path in [Path(__file__), *sorted(SRC.glob("*.py")), *sorted((B/"tests").glob("test*.py")),
                 BASE/"frames-3.pt", BASE/"validation.csv", BASE/"config.json",
                 B.parent/"Пилот A/configs/synthetic_split.csv",
                 *sorted((B/"результаты/reference").glob("development/*.csv")),
                 *sorted((B/"результаты/reference").glob("validation/*.csv"))]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    if fusion_source:
        for path in [*sorted((B.parent/"Пилот A/src").glob("*.py")),
                     *(RUNS/fusion_source/"report"/f"fold-{i}.pt" for i in range(5)),
                     B/"результаты/repeat/validation_repeat-blend.csv"]:
            digest.update(path.read_bytes())
    if pair_source:
        parent = RUNS/pair_source
        digest.update((parent/"state.json").read_bytes())
        for path in sorted((parent/"work").glob("*.npz")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    if motion_source:
        parent = RUNS/motion_source
        for path in [parent/"state.json",parent/"report/config.json",parent/"report/candidates.csv",
                     *sorted((parent/"work").glob("*.npz")),
                     *sorted((parent/"report").glob("pair-*.pt")),
                     *sorted((parent/"report").glob("*sensitive.csv")),
                     parent/"report/validation_repeat-blend.csv"]:
            digest.update(path.read_bytes())
    return digest.hexdigest()


def summarize(folder, out, audit, mode=None):
    from metrics import load, evaluate
    from ground_truth import write_csv
    ref = B/"результаты/reference/validation"
    rows = []
    with (folder/"all.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if int(row["radius"]) != 3:
                continue
            key = row["method"]
            file = BASE/"validation.csv" if key == "adaptive-3" else folder/f"validation_{key}.csv"
            truth, pred = load(ref, file)
            total = evaluate(truth, pred, 3)[0]
            if any(str(v) != row[k] for k, v in total.items()):
                raise ValueError(f"Inconsistent metrics: {key}")
            rows.append(dict(method=key, **total))
    oof = mode in ("oof","stack","repeat","fusion","pairs","motion")
    if oof:
        expected = ["adaptive-3","oof","oof-blend","oof-time"]
        if mode=="stack":
            expected.append("stack")
        if mode=="repeat":
            expected = ["adaptive-3","repeat","repeat-blend","repeat-time","repeat-vote"]
        if mode=="fusion":
            expected = ["adaptive-3","b-only","fusion","fusion-blend","repeat-blend"]
        if mode=="pairs":
            expected = ["adaptive-3","joint","pairs","repeat-blend","rescore","sensitive"]
        if mode=="motion":
            expected = ["adaptive-3","gate","motion","motion-pairs","repeat-blend","sensitive","static"]
        if sorted(r["method"] for r in rows) != expected:
            raise ValueError("Incomplete OOF ranking")
    elif len({r["method"] for r in rows}) != 15 or len(rows) != 15:
        raise ValueError("Expected 14 stage 6 variants and adaptive-3")
    rows.sort(key=lambda r: -r["f1"])
    write_csv(out/"ranking.csv", list(rows[0]), rows)
    top = rows[0]
    baseline = next(r for r in rows if r["method"] == "adaptive-3")
    if not audit and not oof:
        with (B/"результаты/refine/all.csv").open(encoding="utf-8-sig") as f:
            previous = {r["method"]: float(r["f1"]) for r in csv.DictReader(f) if r["radius"] == "3"}
        diffs = [dict(method=r["method"], delta_pp=100*(r["f1"]-previous[r["method"]])) for r in rows]
        write_csv(out/"delta.csv", list(diffs[0]), diffs)
    message = (f"validation micro-F1@3 | {top['method']} {top['f1']:.2%} | "
               f"TP {top['tp']} FP {top['fp']} FN {top['fn']} | adaptive-3 {baseline['f1']:.2%}")
    if oof and top["method"] == "adaptive-3":
        message = message.rsplit(" | ", 1)[0]+f" | best new: {rows[1]['method']} {rows[1]['f1']:.2%}"
    atomic(out/"summary.txt", message+"\n")
    print(message, flush=True)


def plan(mode, run):
    work, report = run/"work", run/"report"
    inputs = OLD if mode == "replay" else work
    yield "tests", ["-m", "unittest", "discover", "-s", "tests"]
    if mode == "motion":
        for stage in ("features","calibrate","validation","verify"):
            yield "motion-"+stage, ["src/motion12.py","--run",run,"--stage",stage]
        return
    if mode == "pairs":
        for stage in ["cache", *map(str,range(5)), "calibrate", "validation"]:
            yield "pairs-"+stage, ["src/pairs11.py","--run",run,"--stage",stage]
        return
    if mode == "fusion":
        for stage in ["audit", *map(str,range(5)), "calibrate", "validation"]:
            yield "fusion-"+stage, ["src/fusion10.py", "--run", run, "--stage", stage]
        return
    yield "baseline", ["src/heatmap_check.py", "--folder", BASE]
    if mode == "audit":
        return
    if mode == "diagnostic":
        for stage in ("development","validation","analysis"):
            yield "diagnostic-"+stage, ["src/diagnose9.py","--run",run,"--stage",stage]
        return
    if mode == "repeat":
        for stage in ["prepare", *map(str,range(5,15)), "calibrate", "validation", "errors"]:
            yield "repeat-"+stage, ["src/repeat8.py", "--run", run, "--stage", stage]
        return
    if mode == "stack":
        yield "stack", ["src/oof_stack.py", "--run", run]
        return
    if mode == "oof":
        for i in range(5):
            yield f"fold-{i}", ["src/oof.py", "--run", run, "--fold", str(i)]
        for stage in ("calibrate", "validation"):
            yield stage, ["src/oof.py", "--run", run, "--stage", stage]
        return
    yield "diagnose", ["src/diagnose6.py"]
    if mode == "full":
        yield "cache", ["src/cache6.py", "--run", work]
        yield "train", ["src/train6.py", "--run", work]
    for stage in ("select", "evaluate"):
        yield stage, ["src/evaluate6.py", "--run", inputs, "--output", report, "--stage", stage]
    yield "consensus", ["src/compare_consensus.py"]
    if mode == "full":
        yield "balanced", ["src/train_balanced.py", "--output", work/"balanced", "--resume"]
    yield "ensemble", ["src/balanced_eval.py", "--run", inputs/"balanced"]
    yield "package", ["src/report6.py"]


def execute(run, state):
    mode = state["mode"]
    report = run/"report"
    report.mkdir(exist_ok=True)
    env = dict(os.environ, FILAMENT_B6_OUTPUT=str(report), PYTHONUTF8="1", PYTHONUNBUFFERED="1")

    def record(status, step):
        state.update(status=status, step=step, updated=datetime.now().isoformat(timespec="seconds"))
        atomic(run/"state.json", json.dumps(state, indent=2, ensure_ascii=False))
    step = "start"
    try:
        for step, args in plan(mode, run):
            if step in state["done"]:
                continue
            record("running", step)
            print(step, flush=True)
            with (run/f"{step}.log").open("a", encoding="utf-8") as log:
                print(datetime.now(), args, file=log, flush=True)
                subprocess.run([sys.executable, *args], cwd=B, env=env, check=True,
                               stdout=log, stderr=subprocess.STDOUT)
            state["done"].append(step)
            record("running", step)
        step = "summary"
        if mode == "diagnostic":
            message = (report/"summary.txt").read_text(encoding="utf-8")
            atomic(run/"summary.txt", message)
            print(message,flush=True)
        else:
            summarize(B/"результаты/refine" if mode == "audit" else report, run, mode == "audit", mode)
        record("complete", step)
    except BaseException:
        record("failed", step)
        with (run/"errors.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        print(f"Stopped at {step}. See {run} and resume with --resume {run.name}", file=sys.stderr)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mode", choices=["audit", "replay", "full", "oof"], default="audit")
    group.add_argument("--resume", metavar="RUN_ID")
    group.add_argument("--stack", metavar="OOF_RUN_ID")
    group.add_argument("--repeat", metavar="OOF_RUN_ID")
    group.add_argument("--diagnostic", metavar="REPEAT_RUN_ID")
    group.add_argument("--fusion", metavar="OOF_RUN_ID")
    group.add_argument("--pairs", metavar="DIAGNOSTIC_RUN_ID")
    group.add_argument("--motion", metavar="PAIRS_RUN_ID")
    group.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        files = sorted(RUNS.glob("*/state.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        for file in files[:5]:
            s = json.loads(file.read_text(encoding="utf-8"))
            print(file.parent.name, s["status"], s["step"], s["updated"])
            if s["status"] == "complete":
                print((file.parent/"summary.txt").read_text(encoding="utf-8").strip())
        if not files:
            print("No runs")
        return
    if args.resume:
        if not re.fullmatch(r"\d{8}-\d{6}-(audit|full|replay|oof|stack|repeat|diagnostic|fusion|pairs|motion)-[a-f0-9]{6}", args.resume):
            parser.error("Use a run ID from --status")
        run = RUNS/args.resume
        state = json.loads((run/"state.json").read_text(encoding="utf-8"))
        if state["status"] == "complete":
            print((run/"summary.txt").read_text(encoding="utf-8"))
            return
        if fingerprint(state.get("source") if state["mode"]=="fusion" else None,
                       state.get("source") if state["mode"]=="pairs" else None,
                       state.get("source") if state["mode"]=="motion" else None) != state["fingerprint"]:
            parser.error("Sources or reference changed. Start a fresh run.")
    else:
        parent = args.stack or args.repeat or args.diagnostic or args.fusion or args.pairs or args.motion
        if parent:
            kind = "repeat" if args.diagnostic else "oof"
            if args.pairs:
                kind = "diagnostic"
            if args.motion:
                kind = "pairs"
            if not re.fullmatch(r"\d{8}-\d{6}-"+kind+r"-[a-f0-9]{6}", parent):
                parser.error(f"Use a completed {kind} run ID")
            source = RUNS/parent/"state.json"
            if not source.exists() or json.loads(source.read_text())["status"]!="complete":
                parser.error(f"{kind} run is missing or incomplete")
            args.mode = "diagnostic" if args.diagnostic else ("stack" if args.stack else "repeat")
            if args.fusion:
                args.mode = "fusion"
            if args.pairs:
                args.mode = "pairs"
            if args.motion:
                args.mode = "motion"
        run = RUNS/(datetime.now().strftime("%Y%m%d-%H%M%S")+f"-{args.mode}-{uuid4().hex[:6]}")
        run.mkdir(parents=True)
        state = dict(mode=args.mode, fingerprint=fingerprint(args.fusion,args.pairs,args.motion), done=[])
        if parent:
            state["source"] = parent
    print(run, flush=True)
    # OS releases the lock even after an interrupted Python process.
    with (RUNS/"runner.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(run, state)


if __name__ == "__main__":
    main()
