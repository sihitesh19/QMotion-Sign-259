"""Internal isolated GPU worker: run one model / fold or one smoke test."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import config as C
from qmotion_models import QMotionModel, infidelity_triplet, parameter_count, verify_encoder_math
from qmotion_common import (read_json,write_json,read_csv,write_csv,confusion,measures,
                            balanced_batches,save_confusion,plot_history,ordered_labels)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    # Paper's FP32 protocol: disable TF32 reduced-precision matmul/conv.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)


class RecordingData:
    def __init__(self,root,rows,normalizer,cache):
        self.root=Path(root).resolve();self.rows=rows;self.cache={} if cache else None
        self.mu=np.asarray(normalizer["mean"],dtype=np.float32)
        self.scale=np.asarray(normalizer["scale"],dtype=np.float32)

    def get(self,i):
        if self.cache is not None and i in self.cache:return self.cache[i]
        row=self.rows[i];path=(self.root/row["processed_path"]).resolve()
        if self.root not in path.parents:raise ValueError("Recording path escapes processed directory.")
        x=np.load(path,allow_pickle=False)
        if x.shape!=(int(row["processed_frames"]),len(C.MARKER_NAMES),3) or x.dtype!=np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid processed array: {row['recording_id']}")
        x=np.ascontiguousarray((x-self.mu)/self.scale,dtype=np.float32)
        if not np.isfinite(x).all():raise ValueError("Nonfinite normalized array.")
        if self.cache is not None:self.cache[i]=x
        return x

    def batch(self,indices,device):
        arrays=[self.get(i) for i in indices]
        # One host-to-GPU transfer; split into native lengths on device.
        packed=torch.from_numpy(np.concatenate(arrays,axis=0)).to(device)
        sequences=list(packed.split([len(x) for x in arrays],dim=0))
        y=torch.tensor([int(self.rows[i]["class_id"]) for i in indices],dtype=torch.long,device=device)
        s=torch.tensor([int(self.rows[i]["subject_id"]) for i in indices],dtype=torch.long,device=device)
        return sequences,y,s


def lr_at(epoch,epochs):
    warm=min(C.WARMUP_EPOCHS,epochs)
    if epoch<=warm:return C.LR*epoch/max(1,warm)
    progress=(epoch-warm-1)/max(1,epochs-warm-1)
    return C.LR*.5*(1+math.cos(math.pi*progress))


def train_batch(model,data,indices,optimizer,device):
    seq,y,s=data.batch(indices,device)
    optimizer.zero_grad(set_to_none=True)
    logits,features=model(seq)
    ce=nn.functional.cross_entropy(logits,y)
    trip=infidelity_triplet(features,y,s,C.TRIPLET_MARGIN)
    loss=ce+C.TRIPLET_LAMBDA*trip
    if not bool(torch.isfinite(loss)):raise RuntimeError("Nonfinite training loss.")
    loss.backward()
    grad=nn.utils.clip_grad_norm_(model.parameters(),C.GRAD_CLIP,error_if_nonfinite=True)
    optimizer.step()
    return np.array([float(loss.detach()),float(ce.detach()),float(trip.detach()),
                     float((logits.argmax(1)==y).float().mean()*100)],dtype=np.float64),float(grad)


@torch.no_grad()
def evaluate(model,data,device,classes,batch_size,save_features=False):
    model.eval()
    y_all=[];p_all=[];emb=[];loss=0.0
    for start in range(0,len(data.rows),batch_size):
        ids=list(range(start,min(start+batch_size,len(data.rows))))
        seq,y,_=data.batch(ids,device)
        logits,features=model(seq)
        if not bool(torch.isfinite(logits).all()): raise RuntimeError("Nonfinite evaluation logits.")
        loss+=float(nn.functional.cross_entropy(logits,y,reduction="sum"))
        y_all.extend(y.cpu().tolist());p_all.extend(logits.argmax(1).cpu().tolist())
        if save_features:emb.append(features.flatten(1).cpu().numpy())
    cm=confusion(y_all,p_all,classes)
    m=measures(cm)
    return dict(ce=loss/len(y_all),accuracy=m["accuracy"],macro_f1=m["macro_f1"],
                y=y_all,pred=p_all,cm=cm,features=np.concatenate(emb) if emb else None)


def atomic_checkpoint(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp);tmp.replace(path)


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def smoke(model,data,optimizer,device,args,classes):
    err=verify_encoder_math(device);seed_all(args.seed)
    print(f"Quaternion vs sequential matrix check: max absolute error {err:.3g}",flush=True)
    batches=balanced_batches(data.rows,args.seed,p=C.BATCH_SIZE//4,k=4)
    batch=max(batches,key=lambda ids:sum(int(data.rows[i]["processed_frames"]) for i in ids))
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    stats,grad=train_batch(model,data,batch,optimizer,device)
    if model.encoder.A.grad is None or model.encoder.B.grad is None:
        raise RuntimeError("Encoder did not receive gradients.")
    grad_a=float(model.encoder.A.grad.norm());grad_b=float(model.encoder.B.grad.norm())
    if not np.isfinite([grad_a,grad_b]).all() or grad_a==0 or grad_b==0:
        raise RuntimeError("Encoder gradient check failed.")
    model.eval()
    with torch.no_grad():
        seq,y,_=data.batch(batch[:min(4,len(batch))],device)
        logits,f=model(seq)
        norm_error=float((f.norm(dim=-1)-1).abs().max())
        if logits.shape!=(len(seq),classes) or norm_error>2e-5:
            raise RuntimeError("Invalid logits or terminal Bloch vector norm.")
    torch.cuda.synchronize(device)
    result=dict(status="PASSED",classifier=args.model,fold=args.fold,chunk=args.chunk,
                batch_size=len(batch),peak_gpu_allocated_gb=torch.cuda.max_memory_allocated(device)/1024**3,
                peak_gpu_reserved_gb=torch.cuda.max_memory_reserved(device)/1024**3,
                matrix_equivalence_max_error=err,bloch_unit_norm_max_error=norm_error,
                encoder_grad_A=grad_a,encoder_grad_B=grad_b,finite_loss=float(stats[0]),
                signature=args.signature,gpu=torch.cuda.get_device_name(device),
                pytorch_version=torch.__version__,cuda_version=torch.version.cuda)
    write_json(args.out/"smoke_report.json",result)
    print(f"SMOKE PASSED: {args.model} | GPU peak allocated {result['peak_gpu_allocated_gb']:.2f} GB",flush=True)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Activate your GPU-enabled PyTorch environment.")
    device=torch.device("cuda:0")
    seed_all(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    fold_dir=args.splits/f"fold_{args.fold:02d}"
    classes=ordered_labels(read_json(args.splits/"class_mapping.json"))
    norm=read_json(fold_dir/"normalization.json")
    train=RecordingData(args.pre,read_csv(fold_dir/"train.csv"),norm,not args.no_cache and not args.smoke)
    model=QMotionModel(args.model,len(C.MARKER_NAMES),len(classes),chunk=args.chunk).to(device)
    enc_count=parameter_count(model.encoder);clf_count=parameter_count(model.classifier)
    if enc_count!=21*len(C.MARKER_NAMES):raise AssertionError("Encoder parameter count mismatch.")
    optimizer=torch.optim.AdamW(model.parameters(),lr=C.LR,weight_decay=C.WEIGHT_DECAY)
    print(f"{args.model} | fold {args.fold} | {torch.cuda.get_device_name(device)} | "
          f"parameters={enc_count+clf_count:,} | chunk={args.chunk} | FP32",flush=True)
    if args.smoke:
        smoke(model,train,optimizer,device,args,len(classes));return
    val=RecordingData(args.pre,read_csv(fold_dir/"val.csv"),norm,not args.no_cache)
    last=args.out/"last_checkpoint.pt"
    start_epoch=1;history=[];best_acc=-1.;best_ce=float("inf");best_epoch=0;best_state=None
    if last.exists():
        # Only load the local checkpoints created by this script.
        state=torch.load(last,map_location="cpu",weights_only=False)
        if state["signature"]!=args.signature:raise ValueError("Checkpoint configuration changed; use a new output directory.")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        history=state["history"];best_acc=state["best_acc"];best_ce=state["best_ce"]
        best_epoch=state["best_epoch"];best_state=state["best_state"];start_epoch=state["epoch"]+1
        torch.random.set_rng_state(state["torch_rng"]);torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"])
        del state
        print(f"Resuming from epoch {start_epoch}",flush=True)
    started=time.perf_counter();torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch,args.epochs+1):
        epoch_t=time.perf_counter();model.train()
        lr=lr_at(epoch,args.epochs)
        for g in optimizer.param_groups:g["lr"]=lr
        batches=balanced_batches(train.rows,args.seed+epoch,p=C.BATCH_SIZE//4,k=4)
        sums=np.zeros(4);n=0
        for step,batch in enumerate(batches,1):
            vals,_=train_batch(model,train,batch,optimizer,device)
            sums+=vals*len(batch);n+=len(batch)
            if step==1 or step%10==0 or step==len(batches):
                print(f"{args.model} F{args.fold} E{epoch}/{args.epochs} "
                      f"batch {step}/{len(batches)} loss {vals[0]:.4f}",flush=True)
        train_m=sums/n
        valid=evaluate(model,val,device,len(classes),args.eval_batch)
        record=dict(epoch=epoch,learning_rate=lr,train_loss=float(train_m[0]),
                    train_ce=float(train_m[1]),train_triplet=float(train_m[2]),train_accuracy=float(train_m[3]),
                    val_ce=valid["ce"],val_accuracy=valid["accuracy"],val_macro_f1=valid["macro_f1"],
                    epoch_seconds=time.perf_counter()-epoch_t)
        history.append(record)
        if valid["accuracy"]>best_acc or (valid["accuracy"]==best_acc and valid["ce"]<best_ce):
            best_acc,best_ce,best_epoch=valid["accuracy"],valid["ce"],epoch
            best_state=snapshot(model)
        torch.cuda.synchronize(device)
        print(f"Epoch {epoch}: train loss {record['train_loss']:.4f} | val acc {best_acc:.2f}% best "
              f"(current {valid['accuracy']:.2f}%) | val F1 {valid['macro_f1']:.2f}% | {record['epoch_seconds']:.1f}s",flush=True)
        atomic_checkpoint(last,dict(signature=args.signature,epoch=epoch,model=model.state_dict(),
                          optimizer=optimizer.state_dict(),history=history,best_acc=best_acc,best_ce=best_ce,
                          best_epoch=best_epoch,best_state=best_state,torch_rng=torch.random.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),numpy_rng=np.random.get_state()))
        write_csv(args.out/"history.csv",history)

    if best_state is None:raise RuntimeError("No best validation checkpoint.")
    model.load_state_dict(best_state)
    atomic_checkpoint(args.out/"best_model.pt",dict(model=best_state,epoch=best_epoch,
                       classifier=args.model,marker_names=list(C.MARKER_NAMES),class_names=classes,
                       normalizer=norm,signature=args.signature))
    # Test set is read only after model selection has finished.
    test=RecordingData(args.pre,read_csv(fold_dir/"test.csv"),norm,False)
    result=evaluate(model,test,device,len(classes),args.eval_batch,save_features=True)
    predictions=[]
    for row,y,p in zip(test.rows,result["y"],result["pred"]):
        predictions.append(dict(fold=args.fold,classifier=args.model,recording_id=row["recording_id"],
                                subject=row["subject"],true_id=y,true_label=classes[y],
                                predicted_id=p,predicted_label=classes[p],correct=int(y==p)))
    write_csv(args.out/"test_predictions.csv",predictions)
    np.save(args.out/"test_bloch_features.npy",result["features"],allow_pickle=False)
    test_m=save_confusion(args.out,result["cm"],classes,f"{args.model} Fold {args.fold}")
    plot_history(args.out,history)
    metrics=dict(status="COMPLETED",classifier=args.model,fold=args.fold,fold_hash=args.fold_hash,
                 signature=args.signature,epochs=args.epochs,best_epoch=best_epoch,
                 best_val_accuracy=best_acc,best_val_ce=best_ce,test_ce=result["ce"],**test_m,
                 train_recordings=len(train.rows),val_recordings=len(val.rows),test_recordings=len(test.rows),
                 encoder_parameters=enc_count,classifier_parameters=clf_count,total_parameters=enc_count+clf_count,
                 precision="FP32",seed=args.seed,gpu=torch.cuda.get_device_name(device),encoder_chunk=args.chunk,
                 pytorch_version=torch.__version__,cuda_version=torch.version.cuda,
                 total_epoch_seconds=float(sum(r["epoch_seconds"] for r in history)),
                 current_process_peak_gpu_gb=torch.cuda.max_memory_allocated(device)/1024**3)
    # Completion marker is written last, after results/checkpoints/plots are saved.
    write_json(args.out/"metrics.json",metrics)
    print(f"COMPLETE | {args.model} fold {args.fold} | test accuracy {metrics['accuracy']:.2f}% | "
          f"Macro F1 {metrics['macro_f1']:.2f}%",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True,choices=C.CLASSIFIER_NAMES)
    p.add_argument("--fold",type=int,required=True);p.add_argument("--pre",type=Path,required=True)
    p.add_argument("--splits",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--signature",required=True);p.add_argument("--fold-hash",required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--epochs",type=int,default=C.EPOCHS)
    p.add_argument("--chunk",type=int,default=8);p.add_argument("--eval-batch",type=int,default=32)
    p.add_argument("--no-cache",action="store_true");p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if min(args.epochs,args.chunk,args.eval_batch)<1:p.error("Positive epochs, chunk, eval batch required.")
    try:run(args)
    except torch.cuda.OutOfMemoryError:
        print("GPU_OOM: rerun with a smaller encoder chunk size",flush=True)
        raise SystemExit(42)


if __name__=="__main__":
    main()
