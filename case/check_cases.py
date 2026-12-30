"""Reconstruct the example and the paired transition counts from the public D-panel files. No third-party packages."""
from pathlib import Path
import argparse, csv, hashlib, io, json
from collections import Counter,defaultdict
def need(x):
    if not x:raise ValueError("Input or counts differ from the archived D panel.")
def main(archive,out):
    pins={k:h for h,k in (r.split("  ",1) for r in (archive/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines())}
    def table(k):
        b=(archive/k).read_bytes()
        need(hashlib.sha256(b).hexdigest()==pins[k])
        return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))
    cases=table("results/stats/cases.csv")
    layers=table("data/main/layers.csv")
    nets=table("data/main/net.csv")
    mixed=table("results/secondary/mixed_methods.csv")
    def key(r):return r["model"],r["image"],r["dtype"],r["arm"]
    ex=("ViT","0","fp16","last")
    groups=defaultdict(dict)
    labels=defaultdict(dict)
    for r in layers:labels[key(r)][r["layer"]]=r
    for r in cases:groups[key(r)][r["method"]]=r
    need((len(labels),len(groups),len(layers),len(cases),len(nets))==(1000,1000,24000,7000,1000))
    totals=Counter()
    output=[]
    for k,g in groups.items():
        target=g["joint"]["target"]
        clean=target=="-1"
        for method,r in g.items():
            ls=labels[k]
            alarm={j for j,t in ls.items() if t[method] in ("low","R","M")}
            abstain={j for j,t in ls.items() if t[method]=="abstain"}
            ok=not abstain and alarm==(set() if clean else {target})
            need(alarm==set(r["alarms"].split()) and abstain==set(r["abstain_layers"].split()) and int(r["success"])==int(ok))
            totals[("clean_" if clean else "rollback_")+method]+=int(ok)
        a,b=g["joint"],g["adaptive"]
        if a["success"]==b["success"]:continue
        need(b["success"]=="1")
        target_alert=target in a["alarms"].split()
        other_alarm=bool(set(a["alarms"].split())-{target})
        other_tie=bool(set(a["abstain_layers"].split())-{target})
        category=("both" if other_alarm and other_tie else "other_alarm" if other_alarm else
                  "other_abstain" if other_tie else "target_abstain" if target in a["abstain_layers"].split() else "unexpected")
        if not clean:
            need(target_alert==(category!="target_abstain"))
            totals["restored_"+category]+=1
        output.append(dict(model=k[0],image=k[1],dtype=k[2],arm=k[3],target=target,
               joint_alarm=a['alarms'],joint_abstain=a['abstain_layers'],
               adaptive_alarm=b['alarms'],adaptive_abstain=b["abstain_layers"],reason=category))
    need([totals['restored_'+s] for s in ('other_alarm','other_abstain','both','target_abstain')]==[47,12,3,4])
    need([totals[u] for u in ('rollback_joint','rollback_adaptive','clean_joint','clean_adaptive','rollback_pair')]==[709,775,175,194,800])
    need(len(output)==85)
    example=[labels[ex][str(i)] for i in range(25)]
    need([groups[ex][m]['alarms'] for m in ('tolerance','joint','adaptive','pair')]==["","11 24","24","24"])
    need([z["layer"] for z in example if z['ask']=='1']==['11'])
    need((example[11]["dx"],example[11]["joint"],example[11]["adaptive"])==("wide","R","wide"))
    need(example[24]["joint"]==example[24]["adaptive"]==example[24]["dx"]=="low")
    clean,=[n for n in nets if key(n)==ex[:3]+("clean",)]
    run,=[n for n in nets if key(n)==ex]
    need(run["logits"]==clean["logits"] and run["loss"]==clean["loss"])
    need([int(r['located']) for r in mixed if r['method'] in ('joint','adaptive','pair')]==[704,5,770,717,798,776])
    summaries=dict(sorted(totals.items()),example_loss=float(run["loss"]),example_ratio_max=max(float(x['ratio']) for x in example),
             example_rel_l2_percent=100*float(run["grad_delta_l2"])/float(run["grad_clean_l2"]),
             local_probes=sum(int(x["ask"]) for x in layers))
    need(summaries["local_probes"]==353)
    out.mkdir(parents=True,exist_ok=True)
    for name,tab in [("transitions",output),("example",example)]:
        with (out/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(tab[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(tab)
    (out/"results.json").write_text(json.dumps(summaries,indent=2)+"\n",encoding="utf8",newline="\n")
    print(summaries)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.archive,a.out)
