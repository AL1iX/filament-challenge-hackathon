"""Assemble the B-only archive and exercise its public CLI in a clean directory."""
import tempfile
from finalize import (ROOT,B,PACKAGE,OUT,DATA,WORK,REAL,FROZEN,digest,hashes,
                      zipfile,shutil,subprocess,csv,json,np,time,Path)

ARCHIVE = ROOT/"Filament_Challenge_Track_B.zip"
ENV = WORK/"isolated/Scripts/python.exe"


def assemble():
    lock = json.loads(FROZEN.read_text(encoding="utf-8"))
    if hashes(PACKAGE)!=lock["files"] or digest(OUT/"validation.csv")!=lock["validation"]:
        raise ValueError("Frozen inference mismatch")
    dest = PACKAGE/"evaluation"
    for filename in ("test.csv","validation.csv","test_metrics.csv","test_records.csv",
                     "validation_metrics.csv","validation_records.csv","freeze.json"):
        shutil.copyfile(OUT/filename,dest/filename)
    for name,key in [("metrics.py","metrics"),("ground_truth.py","reference")]:
        if digest(B/"src"/name)!=lock[key]:
            raise ValueError("Scoring code changed")
        shutil.copyfile(B/"src"/name,dest/name)
    card = PACKAGE/"submission.json"
    info = json.loads(card.read_text(encoding="utf-8-sig"))
    weight = PACKAGE/"weights/static.pt"
    info["artifacts"] = [dict(filename="weights/static.pt",sha256=digest(weight),
        size_bytes=weight.stat().st_size,url=None,purpose="16 frozen PointNet models bundled in this ZIP")]
    card.write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    files = sorted(f for f in PACKAGE.rglob("*") if f.is_file() and "__pycache__" not in f.parts
                   and f.suffix in (".md",".py",".csv",".txt",".json",".png",".pt") and f.name!="checksums.json")
    checksum = PACKAGE/"checksums.json"
    checksum.write_text(json.dumps({f.relative_to(PACKAGE).as_posix():digest(f) for f in files},
                                  indent=2),encoding="utf-8")
    with zipfile.ZipFile(ARCHIVE,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in files+[checksum]:
            z.write(path,path.relative_to(PACKAGE))
    if ARCHIVE.stat().st_size>9000000:
        raise ValueError("Archive exceeds 9 MB")
    print(ARCHIVE.name,ARCHIVE.stat().st_size,digest(ARCHIVE),flush=True)


def check():
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        clean = Path(tmp)
        with zipfile.ZipFile(ARCHIVE) as z:
            if z.testzip() is not None:
                raise ValueError("Archive error")
            z.extractall(clean)
        def run(*cmd):
            subprocess.run([ENV,"-E","-s","-B",*cmd],cwd=clean,check=True)
        run("verify.py")
        run("evaluation/check_split.py","--data",DATA)
        inputs = clean/"input"
        inputs.mkdir()
        shutil.copyfile(REAL,inputs/"real.tif")
        with zipfile.ZipFile(DATA/"S0055.zip") as z:
            (inputs/"S0055.tif").write_bytes(z.read("S0055/stack.tif"))
        start = time.monotonic()
        run("src/predict.py","--input","input","--output","out/all.csv","--device","cuda")
        seconds = time.monotonic()-start
        def read(path):
            with path.open(encoding="utf-8") as f:
                return {(r["record"],int(r["frame"]),float(r["x"]),float(r["y"])):float(r["score"])
                        for r in csv.DictReader(f)}
        expected = read(clean/"examples/S0055.csv") | read(clean/"examples/real.csv")
        actual = read(clean/"out/all.csv")
        if expected.keys()!=actual.keys() or len(actual)!=154:
            raise ValueError("Different coordinates")
        error = max(abs(expected[k]-actual[k]) for k in actual)
        if error>1e-6:
            raise ValueError("Different scores")
        result = dict(archive_sha256=digest(ARCHIVE),bytes=ARCHIVE.stat().st_size,
                      device="cuda",records=["S0055","real"],points=len(actual),
                      max_score_error=error,seconds=round(seconds,2))
        print(result,flush=True)
        run("evaluation/check_scores.py","--data",DATA,"--output","out/check")
        (OUT/"archive_check.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    assemble()
    check()
