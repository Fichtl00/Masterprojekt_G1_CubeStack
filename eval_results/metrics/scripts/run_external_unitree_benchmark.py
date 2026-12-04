#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from group2_eval.config import EvaluationConfig
from group2_eval.integrations.external_unitree import AutoStateExtractor,DEFAULT_ALIASES,UnitreeJsonSharedMemory
from group2_eval.integrations.mlflow_tracking import log_evaluation_to_mlflow
from group2_eval.metrics import EpisodeMetricAccumulator,ResourceMonitor
from group2_eval.report import generate_markdown_report
from group2_eval.storage import ResultStore
from group2_eval.success import BlockStackingSuccessDetector
from group2_eval.types import Action,EpisodeResult,Observation,StepSample

def arguments():
    p=argparse.ArgumentParser(description="Evaluate the running Unitree stack without modifying it")
    p.add_argument("--config",default="configs/external_unitree_block_stacking.yaml")
    p.add_argument("--state-shm",default="isaac_sim_state");p.add_argument("--action-shm",action="append",default=None,help="Repeat for custom channels; default auto-detects body and hand channels");p.add_argument("--reset-shm",default="isaac_reset_pose_cmd")
    p.add_argument("--preflight",action="store_true");p.add_argument("--episodes",type=int);p.add_argument("--output");p.add_argument("--poll-hz",type=float,default=20.0);p.add_argument("--reset-category",default="2")
    p.add_argument("--checkpoint",default="unknown",help="Checkpoint label stored with this evaluation (the VLA client loads the checkpoint)")
    p.add_argument("--mlflow",action="store_true",help="Log metrics, plots and artifacts to MLflow")
    p.add_argument("--mlflow-uri",default=None,help="Tracking URI; default: local outputs/mlruns")
    p.add_argument("--mlflow-experiment",default="Group2-Unitree-VLA-Evaluation")
    return p.parse_args()

def main():
    args=arguments();cfg=EvaluationConfig.load(args.config)
    if args.episodes is not None:cfg.episodes_per_scenario=args.episodes
    if args.output:cfg.output_dir=args.output
    state=UnitreeJsonSharedMemory.attach(args.state_shm);reset=UnitreeJsonSharedMemory.attach(args.reset_shm)
    action_names=args.action_shm or ["dds_robot_cmd","isaac_gripper_cmd","isaac_dex3_cmd","isaac_inspire_cmd"]
    actions={name:channel for name in action_names if (channel:=UnitreeJsonSharedMemory.attach(name)) is not None}
    health={"state_shm":state is not None,"action_shms":sorted(actions),"reset_shm":reset is not None}
    if state is None:print(json.dumps({**health,"ready":False,"reason":"Start Isaac Sim first"},indent=2));return 2
    extractor=AutoStateExtractor(DEFAULT_ALIASES);deadline=time.time()+10;payload={};objects={}
    while time.time()<deadline and len(objects)<len(cfg.stack.block_order):
        payload=state.read() or {};objects=extractor.extract_objects(payload);time.sleep(.05)
    health.update({"task_name_seen":payload.get("task_name"),"objects_seen":sorted(objects),"action_seen":any(extractor.extract_action(c.read()) is not None for c in actions.values())})
    ready=all(n in objects for n in cfg.stack.block_order);print(json.dumps({**health,"ready":ready},indent=2))
    if args.preflight or not ready:
        state.close();
        for channel in actions.values():channel.close()
        if reset:reset.close()
        return 0 if ready else 3
    store=ResultStore(cfg.output_dir,record_steps=cfg.record_steps);monitor=ResourceMonitor();detector=BlockStackingSuccessDetector(cfg.stack);period=1/args.poll_hz
    try:
        for episode in range(cfg.episodes_per_scenario):
            accumulator=EpisodeMetricAccumulator(control_hz=args.poll_hz);detector.reset();start=time.perf_counter();reason="max_steps";success=False;previous=None;command_time=None
            for step in range(cfg.max_steps):
                tick=time.perf_counter();raw=state.read() or {};objects=extractor.extract_objects(raw)
                if any(n not in objects for n in cfg.stack.block_order):reason="missing_ground_truth";break
                action_payload={name:channel.read() for name,channel in actions.items()};parts=[]
                for name,value in action_payload.items():
                    extracted=extractor.extract_action(value)
                    if extracted is not None:parts.extend(extracted.values.tolist())
                act=None if not parts else Action.create(parts,extras={"channels":sorted(actions)})
                encoded=json.dumps(action_payload,sort_keys=True) if action_payload else None;latency_proxy=None
                if encoded!=previous:
                    now=time.perf_counter();latency_proxy=None if command_time is None else now-command_time;command_time=now;previous=encoded
                obs=Observation(timestamp_s=tick,objects=objects,extras={"task_name":raw.get("task_name")});stack_status=detector.update(objects);resources=monitor.sample()
                sample=StepSample(timestamp_s=tick,observation=obs,action=act,inference_latency_s=latency_proxy,cpu_percent=resources.cpu_percent,rss_mb=resources.rss_mb,gpu_memory_mb=resources.gpu_memory_mb,extras={"latency_kind":"command_update_interval_proxy"})
                accumulator.record(sample,stack_status);store.write_step(cfg.model_name,cfg.task_name,"baseline",1000+episode,episode,step,sample,stack_status)
                if stack_status.success:success=True;reason="stable_stack_success";break
                if stack_status.failure_reason:reason=stack_status.failure_reason;break
                time.sleep(max(0,period-(time.perf_counter()-tick)))
            metrics=accumulator.finalize(success=success,termination_reason=reason);metrics["wall_duration_s"]=time.perf_counter()-start;metrics["latency_measurement"]="command_update_interval_proxy"
            result=EpisodeResult(cfg.model_name,cfg.task_name,"baseline",1000+episode,episode,success,reason,metrics,{"external_observer":True})
            store.write_episode(result);store.export_csv();print(f"episode={episode+1}/{cfg.episodes_per_scenario} success={success} reason={reason}")
            if episode+1<cfg.episodes_per_scenario:
                if reset is None:print("Reset SHM missing; stopping safely.");break
                reset.write({"reset_category":str(args.reset_category)});time.sleep(2)
        store.export_csv();episodes=Path(cfg.output_dir)/"episodes.jsonl";generate_markdown_report(episodes,Path(cfg.output_dir)/"report.md")
        if args.mlflow:
            default_store=(Path(cfg.output_dir).resolve().parent/"mlruns").as_uri()
            run_id=log_evaluation_to_mlflow(
                cfg.output_dir,
                checkpoint=args.checkpoint,
                tracking_uri=args.mlflow_uri or default_store,
                experiment_name=args.mlflow_experiment,
                extra_params={"poll_hz":args.poll_hz,"max_steps":cfg.max_steps},
            )
            print(f"mlflow_run_id={run_id}")
    finally:
        monitor.close();state.close()
        for channel in actions.values():channel.close()
        if reset:reset.close()
    return 0
if __name__=="__main__":raise SystemExit(main())
