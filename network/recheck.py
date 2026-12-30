"""Offline verification and recomputation, Python 3.10+, NumPy. Run from the extracted kit."""
from pathlib import Path
import csv,hashlib,json,math,subprocess,sys,tempfile
root=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def test(ok,msg):
    if not ok:raise ValueError(msg)
def call(name,*args):
    return subprocess.run([sys.executable,"-B","-X","utf8",str(root/"scripts"/("v25_"+name+".py")),*map(str,args)],
                          cwd=root,check=True,stdout=subprocess.PIPE,encoding="utf8").stdout
def same(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-15)
    except (TypeError,ValueError):return False
def checkcsv(f,g):
    with f.open(encoding="utf8",newline="") as a,g.open(encoding="utf8",newline="") as b:
        for i,(u,v) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True)):
            test(len(u)==len(v) and all(same(x,y) for x,y in zip(u,v)),(g.name,i,u,v))
def main():
    entries=(root/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    for row in entries:
        h,name=row.split("  ",1)
        path=(root/name).resolve()
        test(path.is_relative_to(root) and sha(path)==h,name)
    print("File checks passed",len(entries),flush=True)
    v=json.loads(call("verify","--data","data/main"))
    test(v["status"]=="PASS","replay")
    with tempfile.TemporaryDirectory(prefix="ln25_") as tmp:
        out=Path(tmp)
        for k,code in (("stats","metrics"),("impact","impact")):
            call(code,"--data","data/main","--out",out/k)
        call("secondary","--data","data/main","--replay","data/rerun","--mix","data/mix",
            "--normal","data/normal","--det","data/det","--out",out/"secondary")
        mainstats=json.loads((out/"stats"/"summary.json").read_bytes())
        extra=json.loads((out/"secondary"/"summary.json").read_bytes())
        test(extra==json.loads((root/"results"/"secondary"/"summary.json").read_bytes()),"rerun or intervention mismatch")
        for method,vals in v["methods"].items():
            test(all(mainstats["overall"][method][k]==r for k,r in vals.items()),method)
        n=0
        for k in ("stats","impact","secondary"):
            for ref in (root/"results"/k).glob("*.csv"):
                checkcsv(ref,out/k/ref.name);n+=1
        print("Verified tables",n,"runs",v["runs"],"layers",v["layers"])
        print("Paired contrast",mainstats["primary"]["all"])
        print("Rerun",extra["replay"]["summary_equal"],"changed numerical fields",extra["replay"]["layers"])
        print("PASS")
if __name__=="__main__":main()
