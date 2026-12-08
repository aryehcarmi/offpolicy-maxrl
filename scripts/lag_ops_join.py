"""Verify and attach one provider account to its local controller."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from maxrl.lag_ops import CAPS
from maxrl.lag_ops_worker import code_hash, write_json
from scripts.lag_ops_provision import Aws, AwsError, a3_zone_configs, available_slots

LANES = {"m3":3,"a2":1,"a3":2}
REPO = Path(__file__).resolve().parents[1]
CAPACITY_REFUSALS = {prefix + "InsufficientInstanceCapacity" for prefix in ("", "Client.", "Server.")}
QUOTA_REFUSALS = {prefix + "VcpuLimitExceeded" for prefix in ("", "Client.", "Server.")}


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def locked(path, nonblocking=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as fp:
        fcntl.flock(fp,fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield


def release_binding(root, config, lane):
    if lane.startswith("a") and (root/"aws-release.path").is_file():
        return root/"aws-release.path", config["lanes"]["a1"]["code_sha256"]
    return root/"release.path", config["code_sha256"]


def release_at(root, override, lane="m3"):
    pointer,expected=release_binding(root,read(root/"config.json"),lane)
    release = override or Path(pointer.read_text().strip())
    release = release.resolve(strict=True)
    if code_hash(release) != expected:
        raise ValueError("Durable release differs from controller integration digest")
    return release, expected


def allowance(lane, credit, committed):
    if not all(math.isfinite(x) and x >= 0 for x in (credit,committed)):
        raise ValueError("Credit and outstanding commitments must be finite and nonnegative")
    cap = min(CAPS[lane],credit)
    if cap <= committed:
        raise ValueError("No eligible uncommitted credit remains on this lane")
    return cap


def eligible_ec2_credit(aws, account, now):
    data = aws("billing", "get-credits", "--account-id", account, "--no-payer-account-flag",
               "--start-date", (now-timedelta(days=364)).isoformat(), "--end-date", now.isoformat(),
               region="us-east-1")
    total=0.
    for c in data["credits"]:
        if c.get("creditStatus")!="ENABLED" or "Amazon Elastic Compute Cloud" not in c["applicableProductNames"]:
            continue
        if not datetime.fromisoformat(c["startDate"]) <= now < datetime.fromisoformat(c["endDate"]):
            continue
        amounts=[float(c[k]["currencyAmount"]) for k in ("estimatedAmount","remainingAmount")
                 if k in c and c[k]["currencyCode"]=="USD"]
        if amounts:
            total+=min(amounts)
    return total


def inputs_for_modal(split, panel):
    from maxrl.data import digest
    from maxrl.lag_data import SPLIT_SHA, read_final_panel
    if digest(split)!=SPLIT_SHA:
        raise ValueError("Different Countdown split manifest")
    read_final_panel(panel)
    files = {"data/manifest.json":{"path":str(split),"sha256":SPLIT_SHA},
             "panels/countdown-final.json":{"path":str(panel),"sha256":digest(panel)}}
    for entry in read(split)["panels"].values():
        path=split.parent/entry["file"]
        if digest(path)!=entry["sha256"]:
            raise ValueError(f"Split checksum mismatch: {path}")
        files["data/"+path.name]={"path":str(path),"sha256":entry["sha256"]}
    return files


def command(root, release, argv, *, profile=None, capture=False):
    env={**os.environ,"PYTHONPATH":os.pathsep.join((str(release),str(release/"src"))),
         "LAG_WORKER_RELEASE":str(release)}
    if profile:
        env["MODAL_PROFILE"]=profile
    # cwd and PYTHONPATH point at the exact staged image, even for a non-editable checkout.
    return subprocess.run(argv,cwd=release,env=env,text=True,capture_output=capture,check=True).stdout


def wait_for_probe_cleanup(aws, lane, *, instances=(), wait=time.sleep, clock=time.monotonic):
    # A previous kit may have exited after requesting termination. Look only
    # at this lane's probe instances, never its training workers.
    filters = ["Name=tag:Study,Values=lag-window-v1", f"Name=tag:Lane,Values={lane}",
               "Name=tag:Stage,Values=slot-check",
               "Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down"]
    deadline = clock() + 20 * 60
    while True:
        args = ("--instance-ids", *instances) if instances else ("--filters", *filters)
        rows = aws("ec2", "describe-instances", *args)["Reservations"]
        states = {i["InstanceId"]: i["State"]["Name"] for r in rows for i in r["Instances"]}
        # After requesting termination of a known batch, positively confirm
        # every ID. An incomplete describe response is not a cleanup receipt.
        waiting = [i for i in (instances or states) if states.get(i) != "terminated"]
        if not waiting:
            return
        if clock() >= deadline:
            raise RuntimeError(f"Probe cleanup still pending for {waiting}; rerun start after termination")
        wait(15)


def ec2_slot_probe(aws, cfg, slots, nonce, *, on_measured=None, on_attempt=None, wait=time.sleep, clock=time.monotonic):
    # A matched on-demand allocation measures availability in the same AZ and
    # template as training. Terminate the scoped instances as soon as all run.
    for count in range(slots,0,-1):
        token=hashlib.sha256(f"join|{aws.region}|{cfg['lane']}|{cfg['launch_template']}|{cfg['template_version']}|{nonce}|{count}".encode()).hexdigest()
        attempt = {"availability_zone": cfg.get("availability_zone"), "launch_template": cfg["launch_template"],
                   "count": count, "region": aws.region}
        tags=[{"ResourceType":"instance","Tags":[{"Key":"Study","Value":"lag-window-v1"},
                    {"Key":"Lane","Value":cfg["lane"]},{"Key":"Stage","Value":"slot-check"}]}]
        measurement = None
        try:
            result=aws("ec2","run-instances","--launch-template",json.dumps(
                       {"LaunchTemplateId":cfg["launch_template"],"Version":cfg["template_version"]}),
                       "--count",f"{count}:{count}","--client-token",token,"--user-data",
                       "#!/bin/sh\nshutdown -h +3\n","--tag-specifications",json.dumps(tags))
        except Exception as exc:
            code = exc.code if isinstance(exc, AwsError) else None
            if on_attempt:
                on_attempt({**attempt, "code": code, "error": str(exc)})
            if code in CAPACITY_REFUSALS or code in QUOTA_REFUSALS:
                continue
            raise
        instances=[i["InstanceId"] for i in result["Instances"]]
        try:
            if on_attempt:
                on_attempt({**attempt, "instances": instances})
            if len(instances)!=count:
                raise ValueError("Provider allocated an unexpected instance count")
            end=clock()+180
            while clock()<end:
                rows=aws("ec2","describe-instances","--instance-ids",*instances)["Reservations"]
                states={i["InstanceId"]:i["State"]["Name"] for r in rows for i in r["Instances"]}
                if states.keys()==set(instances) and set(states.values())=={"running"}:
                    measurement = {"slots":count,"instances":instances,"probe_client_token":token,
                                   "measured_at":datetime.now(timezone.utc).isoformat()}
                    break
                if any(v not in {"pending","running"} for v in states.values()):
                    break
                wait(3)
        finally:
            if instances:
                aws("ec2","terminate-instances","--instance-ids",*instances)
                if measurement is not None and on_measured is not None:
                    # Preserve the actual overlapping running observation once
                    # AWS has accepted cleanup, even if cleanup outlives start.
                    on_measured(measurement)
                wait_for_probe_cleanup(aws, cfg["lane"], instances=instances, wait=wait, clock=clock)
        if measurement is not None:
            return measurement
        raise RuntimeError(f"Allocated probe instances {instances} did not reach running together")
    return {"slots":0,"instances":[]}


def recent_observation(previous, scope):
    if not all(previous.get("scope", {}).get(key) == val for key, val in scope.items()):
        return None
    observation = previous.get("measurement", {})
    if observation and timedelta(0) <= datetime.now(timezone.utc) - datetime.fromisoformat(
            observation["measured_at"]) <= timedelta(hours=1):
        return observation
    return None


def verified_ec2_capacity(aws, cfg, account, release_hash, capacity, nonce, journal, *, on_attempt=None):
    scope = {"lane": cfg["lane"], "account": account, "region": aws.region, "code_sha256": release_hash,
             "launch_template": cfg["launch_template"], "template_version": cfg["template_version"]}
    previous = read(journal) if journal.is_file() else {}
    # Bound reuse to the cleanup/restart window. A previous day's measurement
    # cannot demonstrate today's physical capacity in this availability zone.
    evidence = recent_observation(previous, scope)
    if evidence is None:
        def save_measurement(observed):
            write_json(journal, {"scope": scope, "measurement": observed,
                                 "subnet": cfg.get("subnet"), "primary_template": cfg.get("primary_template")})

        evidence = ec2_slot_probe(aws, cfg, capacity, nonce, on_measured=save_measurement, on_attempt=on_attempt)
    # Recheck quota after cleanup, including unrelated use and reservations.
    free = available_slots(aws, account)["free_quota_slots"]
    return {**evidence, "measured_slots": evidence["slots"], "free_quota_slots": free,
            "slots": min(evidence["slots"], capacity, free)}


def a3_capacity(aws, base, report, account, release_hash, capacity, nonce, journal, audit, *, pinned=False):
    primary = {**base, "availability_zone": report["availability_zone"], "subnet": report["subnet"],
               "primary_template": base["launch_template"]}
    attempts = []
    def record(attempt):
        attempts.append(attempt)
        write_json(audit / "zone-attempts.json", attempts)

    # If cleanup previously outlived the join, finish that same measurement.
    saved = read(journal) if journal.exists() else {}
    recent = recent_observation(saved, {"lane": "a3", "region": aws.region, "account": account,
                                        "code_sha256": release_hash})
    retry_subnet = saved.get("subnet") if recent and saved.get("primary_template") == base["launch_template"] else None
    resuming_alternate = retry_subnet and retry_subnet != primary["subnet"]
    if resuming_alternate and pinned:
        raise ValueError("A measured alternate subnet differs from the pinned subnet")

    def candidates():
        if not resuming_alternate:
            yield primary
        if not pinned:
            yield from a3_zone_configs(aws, primary, report, requested=retry_subnet if resuming_alternate else None)

    for cfg in candidates():
        if resuming_alternate and cfg["launch_template"] != saved["scope"]["launch_template"]:
            raise ValueError("Recovered alternate subnet has a different template")
        first = len(attempts)
        evidence = verified_ec2_capacity(aws, cfg, account, release_hash, capacity, nonce, journal, on_attempt=record)
        capacity = min(capacity, evidence["free_quota_slots"])
        evidence.update(availability_zone=cfg["availability_zone"], subnet=cfg["subnet"],
                        launch_template=cfg["launch_template"], attempts=list(attempts))
        if (resuming_alternate or evidence["measured_slots"] or not capacity or not attempts[first:]
                or any(row.get("code") not in CAPACITY_REFUSALS for row in attempts[first:])):
            return cfg, evidence
    if resuming_alternate:
        raise ValueError("Could not verify the previously measured alternate subnet")
    if not pinned and cfg["launch_template"] == base["launch_template"]:
        evidence["reason"] = "No other default public subnet with a g5.xlarge offering, free IPv4 address and internet gateway in the same VPC"
    return cfg, evidence


def existing_account_ids(root, config, lane):
    result=set()
    for key,d in config["lanes"].items():
        if key==lane:
            continue
        prior=root/"noon"/(key+".json")
        if prior.exists() and read(prior).get("account"):
            result.add(read(prior)["account"])
        if d.get("aws_config"):
            uri=read(Path(d["aws_config"])).get("s3_workspace","")
            bucket=uri.removeprefix("s3://").split("/")[0]
            if bucket.rsplit("-",1)[-1].isdigit():
                result.add(bucket.rsplit("-",1)[-1])
    return result


def join(args):
    root=args.root.resolve()
    release,expected=release_at(root,args.release,args.lane)
    lane=args.lane
    cap=allowance(lane,args.credit_usd,args.other_commitments_usd)
    profile=args.profile
    slots=args.slots or LANES[lane]
    if slots<1 or slots>LANES[lane]:
        raise ValueError(f"Enter 1 to {LANES[lane]} slots for {lane}")
    result_path=root/"noon"/(lane+".json")
    with locked(root/"noon"/("."+lane+".lock"),nonblocking=True):
        if result_path.exists():
            prior=read(result_path)
            if prior.get("status")=="verified":
                if prior["profile"]!=profile or prior["code_sha256"]!=expected:
                    raise ValueError("An active lane is already bound to a verified account and source")
                if prior.get("declared_credit_usd")!=args.credit_usd or prior["external_commitment_usd"]!=args.other_commitments_usd:
                    raise ValueError("Existing lane budget differs from the supplied account declaration")
                print(json.dumps(prior,indent=2))
                return
        nonce=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        audit=root/"noon"/"checks"/(lane+"-"+nonce)
        audit.mkdir(parents=True)
        config=read(root/"config.json")
        if lane=="m3":
            modal=args.modal_cli or shutil.which("modal")
            if not modal:
                raise ValueError("Modal CLI missing")
            modal_python=getattr(args,"modal_python",None)
            if not modal_python:
                with open(modal) as f:
                    modal_python=f.readline().strip().removeprefix("#!")
            profiles=json.loads(command(root,release,[modal,"profile","list","--json"],capture=True))
            by_name={p["name"]:p["workspace"] for p in profiles}
            account=by_name[profile]
            occupied={by_name.get(cfg.get("profile")) for key,cfg in config["lanes"].items()
                      if key!=lane and cfg.get("provider")=="modal"}
            if account in occupied:
                raise ValueError("This Modal workspace already supplies another queue lane")
        else:
            aws=Aws(args.aws_cli,profile,args.region)
            account=aws("sts","get-caller-identity")["Account"]
            try:
                audited_credit=eligible_ec2_credit(aws,account,datetime.now(timezone.utc))
            except RuntimeError as exc:
                if "AccessDenied" not in str(exc) and "Unauthorized" not in str(exc):
                    raise
                # The caller entered their currently eligible balance after checking Billing.
                audited_credit=None
            if audited_credit is not None:
                cap=allowance(lane,min(cap,audited_credit),args.other_commitments_usd)
        record={"lane":lane,"profile":profile,"account":account,"code_sha256":expected,"credit_cap_usd":cap,"declared_credit_usd":args.credit_usd,
                "external_commitment_usd":args.other_commitments_usd,"started_at":datetime.now(timezone.utc).isoformat()}
        if lane.startswith("a"):
            record["api_verified_ec2_credit_usd"]=audited_credit
        with locked(root/"controller.lock"):
            config=read(root/"config.json")
            if account in existing_account_ids(root,config,lane):
                raise ValueError("This account already supplies a different lane")
            if release_binding(root,config,lane)[1]!=expected:
                raise ValueError("Controller release changed during preflight")
            write_json(result_path,{**record,"status":"checking","slots":0})
        try:
            if lane=="m3":
                rates=json.loads(command(root,release,[modal,"billing","rates","--profile",profile,"--json"],capture=True))
                from scripts.modal_countdown import hourly_rate
                rate=hourly_rate(rates)
                if rate>1.33 or cap-args.other_commitments_usd<slots*rate*150/3600:
                    raise ValueError("Live Modal price or probe cost exceeds the allowed budget")
                split=(args.split or REPO/"data/manifest.json").resolve()
                write_json(audit/"inputs.json",inputs_for_modal(split,root.parent/"panels/countdown-final.json"))
                helper=[modal_python,str(REPO/"scripts/lag_ops_join_modal.py")]
                options=["--slots",str(slots),"--code",expected]
                command(root,release,[*helper,"prepare",*options,"--inputs",str(audit/"inputs.json"),
                                      "--out",str(audit/"volume.json")],profile=profile)
                command(root,release,[modal,"deploy","-m","scripts.lag_ops_modal"],profile=profile)
                command(root,release,[*helper,"probe",*options,"--out",str(audit/"capacity.json")],profile=profile)
                evidence=read(audit/"capacity.json")
                relay={"kind":"modal","volume":"countdown-maxrl","prefix":"lag-window-v1","profile":profile}
                details={"provider":"modal","profile":profile,"modal_python":modal_python,"code_sha256":expected}
            else:
                if cap-args.other_commitments_usd < slots*1.05*180/3600:
                    raise ValueError("Remaining budget cannot cover the bounded EC2 capacity check")
                cfg_path=root/(lane+".json")
                wait_for_probe_cleanup(aws, lane)
                args_aws=[sys.executable,"-m","scripts.lag_ops_provision","provision","--lane",lane,
                          "--aws-cli",args.aws_cli,"--profile",profile,"--region",args.region,
                          "--config",str(cfg_path),"--report",str(audit/"provision.json")]
                if args.subnet:
                    args_aws+=["--subnet",args.subnet]
                command(root,release,args_aws)
                cfg=read(cfg_path)
                checked=read(audit/"provision.json")
                if checked["account"]!=account:
                    raise ValueError("Provisioned a different AWS account")
                rate=checked["projected_worker_usd_hr"]
                journal = root / "noon" / (lane + "-measured.json")
                capacity = min(slots, checked["free_quota_slots"])
                if lane == "a3":
                    record.update(region=aws.region, probe_attempts=str(audit / "zone-attempts.json"))
                    cfg, evidence = a3_capacity(aws, cfg, checked, account, expected, capacity, nonce, journal,
                                                audit, pinned=bool(args.subnet))
                    if evidence["slots"]:
                        cfg_path = audit / "worker-config.json"
                        write_json(cfg_path, cfg)
                    record.update(region=aws.region, availability_zone=evidence["availability_zone"])
                    if not evidence["slots"]:
                        rejections = [f"{attempt['availability_zone']} x{attempt['count']}: {attempt['code']}"
                                      for attempt in evidence["attempts"] if attempt.get("code")]
                        record["error"] = "; ".join([*rejections, evidence.get("reason", "No verified free slots")])
                else:
                    evidence = verified_ec2_capacity(aws, cfg, account, expected, capacity, nonce, journal)
                write_json(audit/"capacity.json",evidence)
                details={"provider":"aws","aws_config":str(cfg_path),
                         "release_path":str(release),"code_sha256":expected}
                relay={"kind":"s3","profile":profile,"region":args.region,"aws_cli":args.aws_cli,
                       "uri":cfg["s3_workspace"]}
            record.update(status="verified" if evidence["slots"] else "unavailable",slots=evidence["slots"],
                          verified_at=datetime.now(timezone.utc).isoformat(),evidence=str(audit/"capacity.json"),
                          hourly_usd=rate)
            with locked(root/"controller.lock"),locked(root/"relay.lock"):
                cfg=read(root/"config.json")
                if release_binding(root,cfg,lane)[1]!=expected:
                    raise ValueError("Controller release changed during provider verification")
                paths=read(root/"relay.json")
                paths["lanes"][lane]=relay
                cfg["lanes"][lane].update(details,slots=evidence["slots"],credit_cap_usd=cap,
                                          external_commitment_usd=args.other_commitments_usd,hourly_usd=rate)
                write_json(root/"relay.json",paths)
                write_json(root/"config.json",cfg)
                write_json(result_path,record)
            print(json.dumps(record,indent=2))
        except Exception as exc:
            write_json(result_path,{**record,"status":"unavailable","slots":0,"error":str(exc)})
            raise
        if lane.startswith("a") and record["status"] == "verified":
            journal.unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=REPO.parent/"lag-window-artifacts/controller")
    p.add_argument("--release",type=Path,help="Override the immutable controller/release.path")
    p.add_argument("--lane",choices=LANES,required=True)
    p.add_argument("--profile",required=True)
    p.add_argument("--slots",type=int)
    p.add_argument("--credit-usd",type=float,required=True,help="Current eligible credit for this study")
    p.add_argument("--other-commitments-usd",type=float,default=0.)
    p.add_argument("--region",default="us-east-1")
    p.add_argument("--subnet")
    p.add_argument("--aws-cli",default="/usr/local/bin/aws")
    p.add_argument("--modal-cli")
    p.add_argument("--modal-python", help="Python environment containing the selected Modal SDK")
    p.add_argument("--split",type=Path)
    join(p.parse_args())


if __name__=="__main__":
    main()
