"""Manifest validation, balanced batch sampling, and measured-result reporting."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from config import MARKER_NAMES, NUM_FOLDS, CLASSIFIER_NAMES


def read_json(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def write_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(p)
def read_csv(p):
    with Path(p).open(newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def write_csv(p,rows,fields=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if fields is None: fields=list(rows[0]) if rows else []
    with p.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def stable_hash(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def model_folder(name): return name.replace("1D-","1D_")
def ordered_labels(mapping):
    if sorted(mapping.values())!=list(range(len(mapping))):raise ValueError("Invalid class mapping")
    return sorted(mapping,key=mapping.get)


def prepare_protocol(pre, splits):
    """Revalidate all fold assignments against the Stage 2 manifest."""
    pre,splits=Path(pre).resolve(),Path(splits).resolve()
    r=read_json(pre/"preprocessing_report.json")
    s=read_json(splits/"split_report.json")
    if not r.get("ready_for_subject_independent_splitting") or not s.get("ready_for_model_training"):
        raise ValueError("Step 2 or 3 is not complete.")
    if r.get("marker_names_in_id_order")!=list(MARKER_NAMES) or r.get("fitted_normalization") is not False:
        raise ValueError("Processed marker order or normalization status changed.")
    manifest=pre/"preprocessed_manifest.csv"; digest=sha(manifest)
    if s.get("source_preprocessed_manifest_sha256")!=digest:
        raise ValueError("Step 2 manifest changed since Step 3.")
    if s["num_folds"]!=NUM_FOLDS:raise ValueError("Number of folds differs from config.")
    classes=read_json(splits/"class_mapping.json")
    subjects=read_json(splits/"subject_mapping.json")
    if classes!=read_json(pre/"class_mapping.json") or subjects!=read_json(pre/"subject_mapping.json"):
        raise ValueError("Mappings differ between Steps 2 and 3.")
    labels=ordered_labels(classes)
    rows=read_csv(manifest);lookup={x["recording_id"]:x for x in rows}
    if len(lookup)!=len(rows) or len(rows)!=s["total_recordings"]:raise ValueError("Invalid processed manifest")
    all_ids=set(lookup);test_counter=Counter();entries=[]
    for i in range(1,NUM_FOLDS+1):
        fold=splits/f"fold_{i:02d}"
        parts={part:read_csv(fold/f"{part}.csv") for part in ("train","val","test")}
        seen=set();signer_sets={}
        for part,rs in parts.items():
            if not rs:raise ValueError(f"Empty {part} in fold {i}")
            ids={x["recording_id"] for x in rs}
            if len(ids)!=len(rs) or seen&ids or not ids<=all_ids:
                raise ValueError("Duplicate, overlapping or unknown recordings.")
            seen|=ids
            if any(x!=lookup[x["recording_id"]] for x in rs):raise ValueError("Fold row differs from Step 2 manifest.")
            if {x["class_name"] for x in rs}!=set(classes):raise ValueError("Missing class in split.")
            signer_sets[part]={x["subject"] for x in rs}
            if part=="test":test_counter.update(ids)
        if seen!=all_ids or any(signer_sets[a]&signer_sets[b] for a,b in [("train","val"),("train","test"),("val","test")]):
            raise ValueError("Subject leakage or incomplete fold.")
        norm=read_json(fold/"normalization.json")
        if (set(norm["training_subjects"])!=signer_sets["train"] or norm["fit_scope"]!="training_subjects_only"
            or norm["source_preprocessed_manifest_sha256"]!=digest):
            raise ValueError("Normalization not fitted on exactly the training subjects.")
        mu,scale=np.asarray(norm["mean"]),np.asarray(norm["scale"])
        if mu.shape!=(3,) or scale.shape!=(3,) or not np.isfinite(mu).all() or not np.isfinite(scale).all() or (scale<=0).any():
            raise ValueError("Invalid normalization values.")
        entry={"fold":i,"hash":stable_hash({name:sha(fold/name) for name in ("train.csv","val.csv","test.csv","normalization.json")})}
        entries.append(entry)
    if set(test_counter)!=all_ids or set(test_counter.values())!={1}:
        raise ValueError("Outer fold test sets are not a partition.")
    return dict(labels=labels,classes=classes,subjects=subjects,folds=entries,manifest_hash=digest,recording_ids=sorted(all_ids))


def balanced_batches(rows,seed,p=25,k=4):
    """Cover every training recording at least once per epoch; fill full P*K batches.
    Exactly one recording per class/signer is expected (verified dataset layout).
    """
    groups=defaultdict(dict)
    for i,r in enumerate(rows):
        y,s=int(r["class_id"]),int(r["subject_id"])
        if s in groups[y]:raise ValueError("Multiple recordings for a class/signer")
        groups[y][s]=i
    labels=sorted(groups);p=min(p,len(labels))
    if p<2 or k<2 or any(len(groups[y])<k for y in labels):
        raise ValueError("Not enough classes/signers for balanced triplet batches.")
    rng=np.random.default_rng(seed); blocks={}
    for y in labels:
        ids=rng.permutation(list(groups[y].values())).tolist()
        chunks=[ids[i:i+k] for i in range(0,len(ids),k)]
        if len(chunks[-1])<k:
            rest=[i for i in ids if i not in chunks[-1]]
            chunks[-1]+=rng.choice(rest,size=k-len(chunks[-1]),replace=False).tolist()
        blocks[y]=chunks
    batches=[]
    while any(blocks.values()):
        remaining=[y for y in labels if blocks[y]]
        rng.shuffle(remaining)
        remaining.sort(key=lambda y:len(blocks[y]),reverse=True)
        selected=remaining[:p]
        if len(selected)<p:
            selected+=rng.choice([y for y in labels if y not in selected],size=p-len(selected),replace=False).tolist()
        indices=[]
        for y in selected:
            indices.extend(blocks[y].pop() if blocks[y] else rng.choice(list(groups[y].values()),size=k,replace=False).tolist())
        rng.shuffle(indices)
        if len(set(indices))!=p*k:raise AssertionError("Duplicate recording in batch.")
        batches.append(indices)
    if set(i for batch in batches for i in batch)!=set(range(len(rows))):
        raise AssertionError("Incomplete training coverage.")
    return batches


def confusion(y,p,c):
    y,p=np.asarray(y,dtype=int),np.asarray(p,dtype=int)
    if y.shape!=p.shape or y.ndim!=1 or np.any(y<0) or np.any(p<0) or np.any(y>=c) or np.any(p>=c):
        raise ValueError("Invalid predictions")
    return np.bincount(y*c+p,minlength=c*c).reshape(c,c)


def measures(cm):
    a=np.asarray(cm,dtype=float);tp=np.diag(a);support=a.sum(1);pred=a.sum(0)
    precision=np.divide(tp,pred,out=np.zeros_like(tp),where=pred>0)
    recall=np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(tp),where=precision+recall>0)
    return dict(accuracy=float(100*tp.sum()/max(1,a.sum())),macro_f1=float(100*f1.mean()),
                macro_precision=float(100*precision.mean()),macro_recall=float(100*recall.mean()),
                precision=precision,recall=recall,f1=f1,support=support.astype(int))


def save_plot(fig,path):
    import matplotlib.pyplot as plt
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    for ext in (".png",".pdf"):fig.savefig(path.with_suffix(ext),dpi=300,bbox_inches="tight")
    plt.close(fig)


def plot_backend():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    return plt


def save_confusion(out,cm,labels,title):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    row_sum=cm.sum(1,keepdims=True)
    norm=np.divide(cm,row_sum,out=np.zeros_like(cm,dtype=float),where=row_sum>0)
    for data,name in [(cm,"confusion_matrix_counts.csv"),(norm,"confusion_matrix_row_normalized.csv")]:
        with (out/name).open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f);w.writerow(["true_class / predicted_class"]+labels)
            for i,l in enumerate(labels):w.writerow([l]+data[i].tolist())
    m=measures(cm)
    write_csv(out/"per_class_metrics.csv",[dict(class_id=i,class_name=l,precision=float(m["precision"][i]),
               recall=float(m["recall"][i]),f1=float(m["f1"][i]),support=int(m["support"][i])) for i,l in enumerate(labels)])
    plt=plot_backend();n=len(labels);size= max(7,min(15,n*.16))
    fig,ax=plt.subplots(figsize=(size,size))
    im=ax.imshow(norm,cmap="Blues",vmin=0,vmax=1,interpolation="nearest")
    ticks=np.arange(0,n,max(1,int(np.ceil(n/32))))
    ax.set_xticks(ticks,[labels[i] for i in ticks],rotation=90)
    ax.set_yticks(ticks,[labels[i] for i in ticks])
    ax.set(xlabel="Predicted class",ylabel="True class",title=title+" — row-normalized")
    fig.colorbar(im,ax=ax,label="Fraction of true-class recordings")
    save_plot(fig,out/"confusion_matrix")
    # The full count and normalized matrices, with every class label, are in CSV.
    return {k:v for k,v in m.items() if isinstance(v,float)}


def plot_history(out,history):
    plt=plot_backend(); epochs=[r["epoch"] for r in history]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for k,label in [("train_ce","Train CE"),("train_triplet","Train triplet"),("train_loss","Train total"),("val_ce","Validation CE")]:
        axes[0].plot(epochs,[r[k] for r in history],label=label)
    for k,label in [("train_accuracy","Sampled train accuracy"),("val_accuracy","Validation accuracy"),("val_macro_f1","Validation Macro F1")]:
        axes[1].plot(epochs,[r[k] for r in history],label=label)
    axes[0].set(xlabel="Epoch",ylabel="Loss",title="Loss curves")
    axes[1].set(xlabel="Epoch",ylabel="Percent (%)",title="Training and validation")
    for ax in axes:ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.18)
    save_plot(fig,Path(out)/"training_curves")


def aggregate(out,protocol):
    """Aggregate measured outer-fold predictions; never reconstruct paper numbers."""
    out=Path(out);labels=protocol["labels"];c=len(labels);total=len(protocol["recording_ids"])
    dest=out/"comparison";dest.mkdir(exist_ok=True)
    all_fold=[];summary=[]
    for model in CLASSIFIER_NAMES:
        folds=[];predictions=[]
        for e in protocol["folds"]:
            p=out/model_folder(model)/f"fold_{e['fold']:02d}"
            if not (p/"metrics.json").is_file():break
            metrics=read_json(p/"metrics.json")
            if metrics.get("status")!="COMPLETED" or metrics.get("fold_hash")!=e["hash"]:break
            pr=read_csv(p/"test_predictions.csv")
            if len(pr)!=metrics["test_recordings"]:raise ValueError("Prediction count differs from metrics")
            fold_cm=confusion([int(r["true_id"]) for r in pr],[int(r["predicted_id"]) for r in pr],c)
            actual=measures(fold_cm)
            for key in ("accuracy","macro_f1"):
                if not np.isclose(metrics[key],actual[key]):raise ValueError("Metrics/prediction inconsistency")
            folds.append(metrics);predictions+=pr
        if len(folds)!=len(protocol["folds"]):continue
        if len(predictions)!=total or sorted(r["recording_id"] for r in predictions)!=protocol["recording_ids"]:
            raise ValueError("OOF predictions are not exactly one per recording.")
        cm=confusion([int(r["true_id"]) for r in predictions],[int(r["predicted_id"]) for r in predictions],c)
        m=save_confusion(dest/model_folder(model),cm,labels,f"{model} pooled out-of-fold")
        write_csv(dest/model_folder(model)/"out_of_fold_predictions.csv",predictions)
        accuracy=[r["accuracy"] for r in folds];f1=[r["macro_f1"] for r in folds]
        summary.append(dict(classifier=model,folds=len(folds),accuracy_mean=float(np.mean(accuracy)),
                 accuracy_sd=float(np.std(accuracy,ddof=1)),macro_f1_mean=float(np.mean(f1)),
                 macro_f1_sd=float(np.std(f1,ddof=1)),oof_accuracy=m["accuracy"],oof_macro_f1=m["macro_f1"],
                 encoder_parameters=folds[0]["encoder_parameters"],classifier_parameters=folds[0]["classifier_parameters"],
                 total_parameters=folds[0]["total_parameters"]))
        all_fold.extend(folds)
    if not summary:return
    write_csv(dest/"classifier_comparison.csv",summary)
    write_csv(dest/"fold_metrics.csv",all_fold)
    plt=plot_backend();x=np.arange(len(summary));names=[r["classifier"] for r in summary]
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for ax,key,title in [(axes[0],"accuracy","Top-1 accuracy"),(axes[1],"macro_f1","Macro F1")]:
        vals=[r[f"{key}_mean"] for r in summary];sd=[r[f"{key}_sd"] for r in summary]
        ax.bar(x,vals,yerr=sd,capsize=4,color="#376aa5");ax.set_xticks(x,names,rotation=25,ha="right")
        ax.set(ylabel="Percent (%)",title=title+" (mean ± sample SD)",ylim=(0,108))
        ax.grid(axis="y",alpha=.2)
        for k,(v,e) in enumerate(zip(vals,sd)):ax.text(k,min(105,v+e+1),f"{v:.2f}",ha="center",fontsize=9)
    save_plot(fig,dest/"classifier_comparison")
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for model in names:
        rs=[r for r in all_fold if r["classifier"]==model]
        for ax,key,title in [(axes[0],"accuracy","Test accuracy"),(axes[1],"macro_f1","Test Macro F1")]:
            ax.plot([r["fold"] for r in rs],[r[key] for r in rs],marker="o",label=model)
            ax.set(xlabel="Outer fold",ylabel="Percent (%)",title=title,xticks=list(range(1,NUM_FOLDS+1)))
    axes[0].legend(frameon=False,fontsize=8)
    save_plot(fig,dest/"fold_performance")
    print("\nMEASURED CLASSIFIER COMPARISON")
    for r in summary:
        print(f"{r['classifier']}: accuracy {r['accuracy_mean']:.2f} ± {r['accuracy_sd']:.2f}, Macro F1 {r['macro_f1_mean']:.2f} ± {r['macro_f1_sd']:.2f}")
