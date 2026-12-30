"""Offline audit of the full rerun, single-statistic interventions and selected repeats."""
import csv,io,hashlib,json,argparse
from collections import Counter,defaultdict
from pathlib import Path
import v25_verify as v
from v25_verify import require

def rows(path,name):
    with (path/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f,strict=True)

def encode(rs):
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator="\n")
    w.writeheader(); w.writerows(rs)
    return f.getvalue().encode("utf8")

def inspect(folder):
    plan=v.design()
    nets=v.checked_net(v.read_table(folder/"net.csv",v.NET_FIELDS),plan)
    layers,counts=v.checked_layers(v.read_table(folder/"layers.csv",v.LAYER_FIELDS),plan)
    return v.summarise(plan,nets,layers,counts)

def rerun(d,r):
    a,b=inspect(d),inspect(r)
    result=dict(original=a,repeat=b,summary_equal=a==b)
    diffs=[]
    for item in ("net","layers"):
        counter=Counter()
        for x,y in zip(rows(d,item),rows(r,item),strict=True):
            keys=["model","image","dtype","target","arm"]+(["layer"] if item=="layers" else [])
            require(all(x[k]==y[k] for k in keys),"rerun order")
            changes=[k for k in x if x[k]!=y[k]]
            if changes:
                counter.update(changes)
                diffs.append(dict(table=item,model=x["model"],image=x["image"],dtype=x["dtype"],arm=x["arm"],
                                  layer=x.get("layer",""),fields=" ".join(changes)))
        result[item]=dict(rows_changed=sum(t["table"]==item for t in diffs),fields=dict(sorted(counter.items())))
    return result,diffs

def key(r):
    return tuple(r[k] for k in v.KEYS)

def audit_layer(r,t,mode):
    model,_,fmt,_=key(r)
    idx=int(r["layer"])
    require(int(r["target"])==t and idx>=0 and v.LAYERS[model][idx]==r["name"] and
            (int(r["rows"]),int(r["width"]))==v.SHAPES[model][idx],"bad layer")
    require(r["saved"]==("float16" if idx==t and mode=="standard" else "float32"),"storage")
    v.number(r["bias_residual"])
    v.replay(r)
    return idx

def mixed(d,folder):
    original=v.design()
    clean={k:t for k,t in original.items() if t<0}
    design={(m,*k):t for k,t in original.items() if t>=0 for m in ("R","M")}
    cn=v.checked_net(rows(folder,"controls"),clean)
    raw={key(r):r for r in rows(folder,"controls")}
    table={key(r):r for r in rows(d,"net") if r["arm"]=="clean"}
    controls=Counter()
    for k in clean:
        for field in ("logits","loss","image_grad"):
            controls[field]+=table[k][field]!=raw[k][field]
    full={k:{} for k in clean}
    for r in rows(folder,"control_layers"):
        k=key(r)
        idx=audit_layer(r,clean[k],"control")
        require(idx not in full[k],"duplicate control")
        full[k][idx]=r
    require(all(len(z)==len(v.LAYERS[k[0]]) for k,z in full.items()),"control missing")
    clean_pass={m:sum(all(r[m]=="wide" for r in z.values()) for z in full.values()) for m in v.METHODS}
    net={}
    for r in rows(folder,"net"):
        k=(r["intervention"],*key(r))
        t=design[k]
        ck=(*k[1:4],"clean")
        require(k not in net and int(r["target"])==t,"duplicate or bad target")
        require(0<=int(r["changed_stats"])<=int(r["stat_count"])==v.SHAPES[k[1]][t][0],"changed rows")
        require(v.number(r["grad_clean_l2"])==float(raw[ck]["grad_clean_l2"]),"clean norm")
        for col,fp,limit in (("grad","image_grad",150528),("logits","logits",1000)):
            count=int(r[col+"_changed_words"])
            require(0<=count<=limit and bool(count)==(r[fp]!=raw[ck][fp]),fp)
        require(v.number(r["grad_delta_l2"])==0 or int(r["grad_changed_words"])>0,"delta")
        net[k]=r
    require(net.keys()==design.keys(),"missing network configuration")
    sites={k:{} for k in net}
    for r in rows(folder,"layers"):
        k=(r["intervention"],*key(r))
        idx=audit_layer(r,design[k],"mixed")
        require(idx not in sites[k],"duplicate layer")
        sites[k][idx]=r
    cases=[]
    for k,rr in net.items():
        mode,model,image,fmt,arm=k
        t=design[k]
        z=sites[k]
        require(len(z)==len(v.LAYERS[model]),"missing layer")
        c=raw[model,image,fmt,"clean"]
        for method in v.METHODS:
            flags=[i for i,p in z.items() if p[method] in ("R","M","low")]
            abstain=any(p[method]=="abstain" for p in z.values())
            ok=flags==[t] and not abstain
            label=z[t][method]
            cost=sum(int(p["ask"]) if method=="adaptive" else int(p["calls"])-1 if method=="conflict"
                     else int(method=="tie_probe" and p["joint"]=="abstain") for p in z.values())
            cases.append(dict(intervention=mode,model=model,image=image,dtype=fmt,arm=arm,target=t,
                     method=method,located=int(ok),exact=int(ok and label==mode) if method!="tolerance" else "",
                     label=label,abstain=int(abstain),non_target=int(any(i!=t for i in flags)),
                     extra=cost,changed=int(int(rr["changed_stats"])>0),changed_input=int(float(rr["grad_delta_l2"])>0),
                     same_logits=int(rr["logits"]==c["logits"]),same_loss=int(rr["loss"]==c["loss"])))
    data=[]
    for mode in ("R","M"):
        for method in v.METHODS:
            sub=[r for r in cases if r["intervention"]==mode and r["method"]==method]
            require(len(sub)==800,"denominator")
            data.append(dict(intervention=mode,method=method,runs=len(sub),clean_pass=clean_pass[method],
                **{k:sum(r[k] for r in sub) for k in ("located","abstain","non_target","extra","changed",
                                                       "changed_input","same_logits","same_loss")},
                exact=sum(r["exact"] for r in sub) if method!="tolerance" else "",
                **{"target_"+k:sum(r["label"]==k for r in sub) for k in ("wide","R","M","low","abstain")}))
    exception={r["field"]:r for r in rows(folder,"exception")}
    require(len(exception)==15,"missing exception")
    for r in exception.values():
        require(0<=int(r["different"])<=int(r["items"]) and
                bool(int(r["different"]))==(r["clean"]!=r["rollback"]),"exception hashes")
    for arm,typ in (("clean","clean"),("last","rollback")):
        x,=[r for r in rows(d,"net") if key(r)==("ConvNeXt","34","fp16",arm)]
        require(all(x[k]==exception[k][typ] for k in ("image_grad","logits")) and
                x["loss"]==exception["loss"][typ+"_value"],"exception rerun")
    return dict(control_differences=dict(controls),clean_pass=clean_pass,interventions=1600,
                layers=sum(len(z) for z in sites.values()),exception={k:int(r["different"]) for k,r in exception.items()}),cases,data

def repetitions(folder,setting):
    groups=defaultdict(list)
    for r in rows(folder,"layers"):
        k=r["trial"],r["image"],r["arm"]
        require(r["model"]=="ViT" and r["dtype"]=="fp16","repeat network")
        require(audit_layer(r,{"first":0,"clean":-1}[k[2]],"standard")==len(groups[k]),"repeat order")
        groups[k].append(r)
    out=[]
    net=list(rows(folder,"net"))
    require(len(net)==len(groups)==80,"repeats")
    for img in ("23","36"):
        for arm in ("clean","first"):
            sub=[r for r in net if r["image"]==img and r["arm"]==arm]
            require(len(sub)==20 and {r["trial"] for r in sub}==set(map(str,range(20))),"trials")
            for r in sub:
                z=groups[r["trial"],img,arm]
                require(len(z)==25,"layers")
                for field,cols in (("score_hash",tuple(k for k in z[0] if k!="trial")),("decisions",v.METHODS)):
                    h=hashlib.sha256(encode([{k:p[k] for k in cols} for p in z])).hexdigest()
                    require(h==r[field],"repeat scores")
            out.append(dict(setting=setting,image=img,arm=arm,runs=len(sub),
                    **{k:len({r[k] for r in sub}) for k in ("logits","loss","image_grad","score_hash","decisions")},
                    changed_from_clean=sum(float(r["diff_l2"])>0 for r in sub),
                    max_vs_first=max(float(r["first_diff_l2"]) for r in sub)))
    return out

def main():
    p=argparse.ArgumentParser()
    for name in ("data","replay","mix","normal","det","out"):p.add_argument("--"+name,required=True,type=Path)
    args=p.parse_args()
    require(not args.out.exists(),"new output directory required")
    rep,diffs=rerun(args.data,args.replay)
    mx,cases,meth=mixed(args.data,args.mix)
    repeated=repetitions(args.normal,"default")+repetitions(args.det,"deterministic")
    args.out.mkdir(parents=True)
    for name,tab in [("mixed_cases",cases),("mixed_methods",meth),("repeats",repeated),("differences",diffs)]:
        if tab:(args.out/(name+".csv")).write_bytes(encode(tab))
    text=json.dumps(dict(replay=rep,mixed=mx),indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    (args.out/"summary.json").write_text(text,encoding="utf8",newline="\n")
    print("Repeat summaries equal",rep["summary_equal"],rep["net"],rep["layers"])
    print(mx)
    print(encode(meth).decode(),encode(repeated).decode())
if __name__=="__main__":
    main()
