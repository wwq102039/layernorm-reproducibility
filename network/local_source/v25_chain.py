"""Run from the original research workspace. No network or GPU access."""
import csv,hashlib,io,json
from pathlib import Path
from opbench.storage import check_integrity,EXPERIMENTS as E, ROOT,sha
def need(x,k):
    if not x:raise ValueError(k)
def load(p):return json.loads(p.read_bytes())
def csv_bytes(rs):
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator="\n")
    w.writeheader(); w.writerows(rs)
    return f.getvalue().encode("utf8")
folders={
    "sample":"v25_D图像_01","prior":"v25_旧图路径核对_01","main":"v25_D整网实测_01",
    "rerun":"v25_D原样复跑_01","mix":"v25_D单项舍入_01","normal":"v25_D重复_default_01",
    "det":"v25_D重复_deterministic_01","stats":"v25_D统计_01","impact":"v25_D梯度_01"}
def check():
    log={}
    pins={}
    for name,folder in folders.items():
        out=E/folder
        _,files=check_integrity(out)
        pin=sha(out/"SHA256SUMS.txt")
        pins[name]=pin
        need(files=={x.name for x in out.iterdir() if x.name!="SHA256SUMS.txt"},name)
        log[name]=dict(checked_files=len(files),sha256_index=pin)
        if name in ("prior","main","rerun","mix"):
            meta=load(out/"manifest.json")
            st=load(out/"start.json")
            need(all(meta[k]==v for k,v in st["meta"].items()) and st["start"]==meta["start"],"start")
            sm=name=="prior"
            mix=name=="mix"
            keys=["net","layers"]+(["controls","control_layers"] if mix else [])
            pool={k:[] for k in keys}
            n=0
            for model in ("ViT","ConvNeXt"):
                for fmt in ("fp16","bf16"):
                    for i in range(1 if sm else 50):
                        f=out/f"{model}_{fmt}_{i:02d}.json"
                        need(sha(f)==f.with_suffix(".sha256").read_text().strip(),str(f))
                        obj=load(f)
                        n+=1
                        for key in keys:
                            for r in obj[key]:
                                need((r["model"],r["image"],r["dtype"])==(model,i,fmt),str(f))
                                if "layer" in r:
                                    goal="float32" if mix or r["layer"]!=r["target"] else dict(fp16="float16",bf16="bfloat16")[fmt]
                                    need(r["saved"]==goal,"saved")
                            pool[key].extend(obj[key])
            for k,rs in pool.items():need(csv_bytes(rs)==(out/(k+".csv")).read_bytes(),(name,k))
            log[name].update(segments=n,rows={k:len(v) for k,v in pool.items()})
            if not mix:
                need(meta["collector"]==sha(ROOT/"v25_collect.py"),"collector")
                need(all(sha(ROOT/f)==h for f,h in meta["files"].items()),"sources")
                need(meta["plan"]==sha(E/"v25_D整网方案_20261229.md"),"plan")
                if not sm:
                    need(meta["sampling_code"]==sha(ROOT/"v25_sample.py") and meta["sample"]==pins["sample"],"sample")
            if name=="main":base=meta
            if name=="rerun":
                need(all(v==base[k] for k,v in meta.items() if k not in ("start","finished")),"rerun")
        if name in ("mix","normal","det"):
            meta=load(out/"manifest.json")
            need(meta["source"]==pins["main"] and meta["sample"]==pins["sample"] and
                 meta["protocol"]==sha(E/"v25_同图干预方案_20261229.md") and
                 meta["script"]==sha(ROOT/"v25_mixed.py"),"mixed")
            if name!="mix":
                need(meta["plan_repeat"]==sha(E/"v25_重复性检查_20261229.md") and
                     meta["script_repeat"]==sha(ROOT/"v25_repeat.py"),"repeat")
        if name in ("stats","impact"):
            meta=load(out/"summary.json")
            need(meta["sha256"]=={f:sha(E/folders["main"]/f) for f in ("net.csv","layers.csv")},"source CSV")
            need(meta.get("script",meta.get("code_sha256"))==sha(ROOT/("v25_metrics.py" if name=="stats" else "v25_impact.py")),"stats code")
    sample=load(E/folders["sample"]/"manifest.json")
    need(sample["weights"]==base["weights"] and sample["plan"]==base["plan"],"sample hashes")
    all_rows=[]
    for f,h in sample["prior"].items():
        need(sha(E/f/"SHA256SUMS.txt")==h,f)
        values=dict((k,v) for v,k in [s.split("  ",1) for s in (E/f/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines()])
        need(sha(E/f/"images.csv")==values["images.csv"],f)
        all_rows.extend(list(csv.DictReader((E/f/"images.csv").open(encoding="utf-8-sig"))))
    need(len(all_rows)==588,"old")
    all_rows.extend(list(csv.DictReader((E/folders["sample"]/"images.csv").open(encoding="utf-8-sig"))))
    for k in ("path","tensor","file_sha","rgb_sha"):
        need(len({r[k] for r in all_rows})==688,k)
    log["history"]={"previous":588,"new":100,"distinct_per_key":688}
    return log
if __name__=="__main__":print(json.dumps(check(),indent=2))
