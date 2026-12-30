"""Recompute figure series, optionally redrawing plots into a new folder."""
from pathlib import Path
import argparse, csv, math, shutil, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parent

def same(a,b):
    if a==b:
        return True
    try:
        return math.isclose(float(a),float(b),abs_tol=1e-14,rel_tol=1e-12)
    except ValueError:
        return False

def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.reader(f))

def check_csv(a,b):
    for i,(x,y) in enumerate(zip(rows(a),rows(b),strict=True)):
        if not all(same(j,k) for j,k in zip(x,y,strict=True)):
            raise ValueError(f"{a.name} row {i+1} differs")

def run(out,script,*args):
    shutil.copyfile(ROOT/script,out/script)
    subprocess.run([sys.executable,"-X","utf8","-B",str(out/script),*map(str,args)],check=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plot-out",type=Path)
    ap.add_argument("--font",type=Path)
    a=ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        out=a.plot_out or Path(tmp)
        if a.plot_out:
            out.mkdir(parents=True,exist_ok=False)
        run(out,"extract.py","--repo",ROOT.parent)
        series=sorted(ROOT.glob("*.csv"))
        if len(series)!=13:
            raise ValueError("expected 13 data series")
        for f in series:check_csv(f,out/f.name)
        print("PASS: 13 CSV files for panels A, B and C.")
        if a.plot_out:
            font=["--font",a.font] if a.font else []
            run(out,"figures.py","--repo",ROOT.parent,*font)
            run(out,"native_figures.py",*font)
            if any((out/f"fig{i}.{ext}").stat().st_size<100 for i in range(1,10) for ext in ("pdf","png")):
                raise ValueError("incomplete rendering")
            print("PASS: 9 PNG and 9 PDF figures.")

if __name__=="__main__":
    main()
