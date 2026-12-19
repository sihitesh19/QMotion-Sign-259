"""Launch 5 models sequentially on the fixed subject-disjoint outer folds.

Spyder: run step4_gpu_smoke_test.py first, then this file using F5.
Each GPU worker is a separate process, so its CUDA context is released on exit.
Rerun this file to resume an interrupted matching experiment.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import config as C
from qmotion_common import (prepare_protocol,read_json,write_json,stable_hash,
                            sha,model_folder,aggregate)

HERE=Path(__file__).resolve().parent


def execute_worker(cmd,log_path):
    log_path.parent.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env["PYTHONUNBUFFERED"]="1";env["PYTHONIOENCODING"]="utf-8"
    env.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    with log_path.open("a",encoding="utf-8") as log:
        process=subprocess.Popen(cmd,cwd=str(HERE),env=env,stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1)
        try:
            for line in process.stdout:
                print(line.rstrip(),flush=True);log.write(line);log.flush()
            return process.wait()
        except KeyboardInterrupt:
            print("Stopping GPU worker. Completed epoch checkpoints remain available.",flush=True)
            process.terminate()
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            raise
        finally:
            if process.poll() is None:
                process.kill();process.wait()


def launch(args,model,entry,out,signature,chunk,smoke):
    cmd=[sys.executable,"-u",str(HERE/"qmotion_training.py"),"--model",model,
         "--fold",str(entry["fold"]),"--pre",str(args.pre),"--splits",str(args.splits),"--out",str(out),
         "--signature",signature,"--fold-hash",entry["hash"],"--seed",str(C.SEED_BASE+entry["fold"]-1),
         "--epochs",str(args.epochs),"--chunk",str(chunk),"--eval-batch",str(args.eval_batch)]
    if smoke:cmd.append("--smoke")
    if args.no_cache:cmd.append("--no-cache")
    print(f"\nStarting {'smoke' if smoke else 'training'}: {model} fold {entry['fold']} | chunk {chunk}",flush=True)
    code=execute_worker(cmd,out/"worker.log")
    print(f"GPU worker exited (code {code}); its CUDA context has been released.",flush=True)
    return code


def signature_for(base,model,entry):
    return stable_hash({"run_signature":base,"classifier":model,"fold":entry["fold"],"fold_hash":entry["hash"]})


def run_with_oom_retries(args,model,entry,out,signature,chunk,smoke=False):
    while True:
        code=launch(args,model,entry,out,signature,chunk,smoke)
        if code==0:return chunk
        if code==42 and chunk>1:
            chunk=max(1,chunk//2)
            print(f"Retrying with encoder chunk={chunk}; logical batch size unchanged.",flush=True)
            continue
        raise RuntimeError(f"Worker failed for {model}, fold {entry['fold']}. See {out/'worker.log'}. "
                           "Fix the issue and rerun; completed checkpoints are preserved.")


def main(force_smoke=False):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pre",type=Path,default=C.RESULTS_DIR/"step2_preprocessing")
    p.add_argument("--splits",type=Path,default=C.RESULTS_DIR/"step3_cross_validation")
    p.add_argument("--out",type=Path,default=C.RESULTS_DIR/"step4_training")
    p.add_argument("--epochs",type=int,default=C.EPOCHS)
    p.add_argument("--chunk",type=int,default=8,help="Encoder sub-batch only; not the optimizer batch size.")
    p.add_argument("--eval-batch",type=int,default=32)
    p.add_argument("--no-cache",action="store_true",help="Do not cache training/validation arrays in CPU RAM.")
    p.add_argument("--smoke-only",action="store_true")
    args=p.parse_args()
    args.smoke_only=args.smoke_only or force_smoke
    args.pre=args.pre.resolve();args.splits=args.splits.resolve();args.out=args.out.resolve()
    if min(args.epochs,args.chunk,args.eval_batch)<1:p.error("Positive epochs, chunk and evaluation batch required.")
    if args.out in (args.pre,args.splits) or args.pre in args.out.parents or args.splits in args.out.parents:
        raise ValueError("Step 4 must use a separate output directory.")
    if C.BATCH_SIZE<8 or C.BATCH_SIZE%4:raise ValueError("BATCH_SIZE must be divisible by four signers.")
    protocol=prepare_protocol(args.pre,args.splits)
    args.out.mkdir(parents=True,exist_ok=True)
    settings={"protocol":"standard subject-disjoint outer five-fold, train-only normalization",
              "manifest_hash":protocol["manifest_hash"],"fold_hashes":protocol["folds"],"models":C.CLASSIFIER_NAMES,
              "num_classes":len(protocol["labels"]),"num_subjects":len(protocol["subjects"]),"marker_names":list(C.MARKER_NAMES),
              "seed_base":C.SEED_BASE,"epochs":args.epochs,"batch_size_target":C.BATCH_SIZE,"signers_per_class":4,
              "lr":C.LR,"weight_decay":C.WEIGHT_DECAY,"warmup_epochs":C.WARMUP_EPOCHS,"grad_clip":C.GRAD_CLIP,
              "triplet_margin":C.TRIPLET_MARGIN,"triplet_lambda":C.TRIPLET_LAMBDA,"precision":"FP32",
              "encoder":"quaternion-equivalent RzRyRx associative product; no temporal padding or resampling",
              "validation_selection":"highest accuracy, ties lowest validation cross-entropy",
              "code_hashes":{name:sha(HERE/name) for name in ("qmotion_models.py","qmotion_common.py","qmotion_training.py","step4_train.py")}}
    base=stable_hash(settings)
    settings["run_signature"]=base
    file=args.out/"run_settings.json"
    if file.exists() and read_json(file)!=settings:
        raise ValueError("This output folder belongs to a different experiment. Use --out with a fresh directory.")
    write_json(file,settings)
    print(f"Verified fixed folds: {len(protocol['folds'])} | classes: {len(protocol['labels'])} | subjects: {len(protocol['subjects'])}",flush=True)
    print(f"Models: {', '.join(C.CLASSIFIER_NAMES)} | target epochs: {args.epochs}",flush=True)
    # First exercise actual GPU batch, forward/backward, norm and matrix equivalence, for all models.
    first=protocol["folds"][0];chunks={}
    for model in C.CLASSIFIER_NAMES:
        signature=signature_for(base,model,first)
        out=args.out/"smoke_tests"/model_folder(model)
        file=out/"smoke_report.json"
        if file.exists():
            r=read_json(file)
            if r.get("status")=="PASSED" and r.get("signature")==signature:
                chunks[model]=min(args.chunk,int(r["chunk"]))
                print(f"Smoke already passed: {model}",flush=True);continue
        chunks[model]=run_with_oom_retries(args,model,first,out,signature,args.chunk,True)
    if args.smoke_only:
        print("\nALL FIVE GPU SMOKE TESTS PASSED. Run step4_train.py for the full experiment.",flush=True)
        return
    # Finish every fold of one classifier before moving to the next classifier.
    for model in C.CLASSIFIER_NAMES:
        for entry in protocol["folds"]:
            out=args.out/model_folder(model)/f"fold_{entry['fold']:02d}"
            signature=signature_for(base,model,entry)
            file=out/"metrics.json"
            if file.exists():
                m=read_json(file)
                if m.get("status")=="COMPLETED" and m.get("signature")==signature and (out/"test_predictions.csv").is_file():
                    print(f"Already completed: {model} fold {entry['fold']}",flush=True);continue
                raise ValueError(f"Existing metrics conflict with experiment: {out}")
            chunks[model]=run_with_oom_retries(args,model,entry,out,signature,chunks[model])
        # Update measured aggregate results after each fully completed classifier.
        aggregate(args.out,protocol)
    write_json(args.out/"training_complete.json",{"status":"COMPLETED","run_signature":base,
               "models":len(C.CLASSIFIER_NAMES),"folds":len(protocol["folds"]),
               "completed_runs":len(C.CLASSIFIER_NAMES)*len(protocol["folds"]),
               "comparison_directory":"comparison"})
    print(f"\nAll classifier/fold runs completed. Comparison saved in {args.out/'comparison'}",flush=True)


if __name__=="__main__":
    main()
