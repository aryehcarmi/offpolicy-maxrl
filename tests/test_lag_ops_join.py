import json
from pathlib import Path

import pytest

from scripts.lag_ops_join import allowance, ec2_slot_probe, release_at
from scripts.lag_ops_provision import AwsError
from maxrl.lag_ops_worker import code_hash


def test_credit_is_limited_by_account_and_pending_commitments():
    assert allowance("a2",200,25)==150
    assert allowance("m3",178,100)==178
    for credit,used in [(5,7),(float("nan"),1),(20,-1)]:
        with pytest.raises(ValueError):
            allowance("a3",credit,used)


class FakeAWS:
    region="us-east-1"

    def __init__(self, slots):
        self.slots=slots
        self.calls=[]
        self.running=[]
        self.ended=[]

    def __call__(self, service, op, *args):
        self.calls.append((service,op,args))
        if op=="run-instances":
            lo,hi=map(int,args[args.index("--count")+1].split(":"))
            assert lo==hi
            if hi>self.slots:
                raise AwsError("InsufficientInstanceCapacity", "InsufficientInstanceCapacity")
            self.running=[f"i-{x}" for x in range(hi)]
            return {"Instances":[{"InstanceId":i} for i in self.running]}
        if op=="terminate-instances":
            self.ended=self.running
            self.running=[]
            return {}
        assert op=="describe-instances"
        return {"Reservations":[{"Instances":[{"InstanceId":i,"State":{"Name":state}}
                            for state,ls in [("running",self.running),("terminated",self.ended)] for i in ls]}]}


def test_real_probe_counts_actual_overlapping_instances_and_releases():
    aws=FakeAWS(1)
    config={"lane":"a3","launch_template":"lt-test","template_version":"1"}
    result=ec2_slot_probe(aws,config,2,"probe",wait=lambda x:None)
    assert result["slots"]==1 and result["instances"]==aws.ended and not aws.running
    assert [r[1] for r in aws.calls].count("run-instances")==2
    assert [r[1] for r in aws.calls].count("terminate-instances")==1
    assert ec2_slot_probe(FakeAWS(0),config,2,"probe",wait=lambda x:None)["slots"]==0


def test_running_observation_survives_slow_or_partial_termination():
    elapsed = 0
    observations = []

    class SlowAWS(FakeAWS):
        def __call__(self, service, op, *args):
            if op == "describe-instances" and self.ended:
                # An incomplete reply must not be interpreted as all released.
                if elapsed < 30:
                    return {"Reservations": []}
                return {"Reservations": [{"Instances": [
                    {"InstanceId": i, "State": {"Name": "shutting-down" if elapsed < 255 else "terminated"}}
                    for i in self.ended]}]}
            return super().__call__(service, op, *args)

    def advance(seconds):
        nonlocal elapsed
        assert observations[0]["slots"] == 2
        elapsed += seconds

    aws = SlowAWS(2)
    cfg = {"lane":"a3", "launch_template":"lt-test", "template_version":"1"}
    result = ec2_slot_probe(aws, cfg, 2, "nonce", wait=advance, clock=lambda: elapsed,
                            on_measured=observations.append)
    assert result == observations[0] and result["instances"] == aws.ended
    assert elapsed >= 255 and sum(op == "run-instances" for _, op, _ in aws.calls) == 1


def test_resume_observed_probe_checks_scope_and_live_free_quota(tmp_path, monkeypatch):
    from scripts import lag_ops_join as join
    cfg = {"lane":"a3", "launch_template":"lt-test", "template_version":"1"}
    aws = FakeAWS(2)
    journal = tmp_path / "a3-measured.json"
    monkeypatch.setattr(join, "available_slots", lambda *_: {"free_quota_slots": 1})
    first = join.verified_ec2_capacity(aws, cfg, "account", "release", 2, "first", journal)
    assert first["slots"] == 1 and first["measured_slots"] == 2
    # A failed launcher's durable observation survives without duplicating probes.
    monkeypatch.setattr(join, "available_slots", lambda *_: {"free_quota_slots": 2})
    assert join.verified_ec2_capacity(aws, cfg, "account", "release", 2, "again", journal)["slots"] == 2
    assert sum(op == "run-instances" for _, op, _ in aws.calls) == 1
    other = FakeAWS(2)
    join.verified_ec2_capacity(other, cfg, "another-account", "release", 2, "new", journal)
    assert sum(op == "run-instances" for _, op, _ in other.calls) == 1


def test_legacy_probe_cleanup_precedes_new_allocations():
    from scripts import lag_ops_join as join
    replies = iter(["shutting-down", "terminated"])
    def aws(service, op, *args):
        assert op == "describe-instances"
        assert "Name=tag:Stage,Values=slot-check" in args and "Name=tag:Lane,Values=a3" in args
        return {"Reservations": [{"Instances": [{"InstanceId": "i-legacy", "State": {"Name": next(replies)}}]}]}
    waits = []
    join.wait_for_probe_cleanup(aws, "a3", wait=waits.append)
    assert waits == [15]


class ZonedAWS(FakeAWS):
    def __init__(self, responses):
        super().__init__(2)
        self.responses = iter(responses)
        self.launches = []

    def __call__(self, service, op, *args):
        if op == "run-instances":
            value = lambda flag: args[args.index(flag) + 1]
            template = json.loads(value("--launch-template"))["LaunchTemplateId"]
            self.launches.append((template, value("--count"), value("--client-token")))
            response = next(self.responses)
            if response == "ambiguous":
                raise TimeoutError("run-instances timed out")
            if response:
                raise AwsError(f"AWS rejected request ({response})", response)
        return super().__call__(service, op, *args)


def zoned_check(tmp_path, monkeypatch, aws, *, free=2, pinned=False):
    from scripts import lag_ops_join as join
    primary = {"lane":"a3", "region":aws.region, "launch_template":"lt-a", "template_version":"1"}
    report = {"availability_zone":"zone-a", "subnet":"subnet-a"}
    def alternatives(client, base, report, *, requested):
        for letter in "bc":
            if requested is None or requested == "subnet-" + letter:
                yield {**base, "launch_template":"lt-" + letter, "availability_zone":"zone-" + letter,
                       "subnet":"subnet-" + letter}
    monkeypatch.setattr(join, "a3_zone_configs", alternatives)
    monkeypatch.setattr(join, "available_slots", lambda *_: {"free_quota_slots":free})
    return join.a3_capacity(aws, primary, report, "account", "release", 2, "nonce", tmp_path / "journal.json",
                            tmp_path, pinned=pinned)


def test_az_recovery_binds_selected_template_and_reuses_measurement(tmp_path, monkeypatch):
    shortage = "Server.InsufficientInstanceCapacity"
    aws = ZonedAWS([shortage, shortage, None])
    cfg, evidence = zoned_check(tmp_path, monkeypatch, aws)
    assert cfg["launch_template"] == evidence["launch_template"] == "lt-b"
    assert evidence["slots"] == 2 and evidence["availability_zone"] == "zone-b"
    assert [(t, n) for t, n, _ in aws.launches] == [("lt-a","2:2"), ("lt-a","1:1"), ("lt-b","2:2")]
    assert len({token for _, _, token in aws.launches}) == 3
    assert [a.get("code") for a in evidence["attempts"]] == [shortage, shortage, None]
    again, resumed = zoned_check(tmp_path, monkeypatch, aws, free=1)
    assert again == cfg and resumed["slots"] == 1 and len(aws.launches) == 3


@pytest.mark.parametrize("responses,free,pinned,slots", [
    (["InsufficientInstanceCapacity", None], 2, False, 1),
    (["Client.VcpuLimitExceeded", "InsufficientInstanceCapacity"], 2, False, 0),
    (["InsufficientInstanceCapacity"] * 2, 2, True, 0),
    ([None], 0, False, 0),
])
def test_az_recovery_keeps_primary_for_one_slot_quota_or_pin(tmp_path, monkeypatch, responses, free, pinned, slots):
    aws = ZonedAWS(responses)
    cfg, evidence = zoned_check(tmp_path, monkeypatch, aws, free=free, pinned=pinned)
    assert cfg["launch_template"] == "lt-a" and evidence["slots"] == slots
    assert all(template == "lt-a" for template, _, _ in aws.launches)


@pytest.mark.parametrize("response,message", [("ambiguous","timed out"), ("UnauthorizedOperation","Unauthorized")])
def test_ambiguous_or_unauthorized_launch_never_changes_zone(tmp_path, monkeypatch, response, message):
    aws = ZonedAWS([response])
    with pytest.raises((TimeoutError, AwsError), match=message):
        zoned_check(tmp_path, monkeypatch, aws)
    assert len(aws.launches) == 1
    assert message in json.loads((tmp_path / "zone-attempts.json").read_text())[0]["error"]


def test_alternate_cleanup_error_retries_same_measurement(tmp_path, monkeypatch):
    from scripts import lag_ops_join as join
    aws = ZonedAWS(["InsufficientInstanceCapacity", "InsufficientInstanceCapacity", None])
    with monkeypatch.context() as patch:
        def interrupted(*args, **kwargs):
            raise RuntimeError("cleanup pending")
        patch.setattr(join, "wait_for_probe_cleanup", interrupted)
        with pytest.raises(RuntimeError, match="cleanup pending"):
            zoned_check(tmp_path, patch, aws)
    cfg, evidence = zoned_check(tmp_path, monkeypatch, aws)
    assert cfg["launch_template"] == "lt-b" and evidence["slots"] == 2 and len(aws.launches) == 3


def test_release_path_compared_to_exact_controller_source(tmp_path):
    release=tmp_path/"release"
    release.mkdir()
    for key in ("uv.lock","pyproject.toml"):
        (release/key).write_text(key)
    root=tmp_path/"controller"
    root.mkdir()
    (root/"release.path").write_text(str(release))
    key=code_hash(release)
    (root/"config.json").write_text(json.dumps({"code_sha256":key}))
    assert release_at(root,None)==(release,key)
    (release/"uv.lock").write_text("different")
    with pytest.raises(ValueError):
        release_at(root,None)


@pytest.mark.parametrize("lane_id", ["a2", "a3"])
def test_pre_noon_join_stages_aws_release_and_publishes_verified_capacity(tmp_path,monkeypatch,lane_id):
    from argparse import Namespace
    from datetime import datetime
    from scripts import lag_ops_join as join
    root=tmp_path/"controller"
    root.mkdir()
    deploy=tmp_path/"aws-release"
    deploy.mkdir()
    for f in ("uv.lock","pyproject.toml"):
        (deploy/f).write_text(f)
    digest=code_hash(deploy)
    (root/"aws-release.path").write_text(str(deploy))
    def write(path,value):
        path.write_text(json.dumps(value))
    write(root/"config.json",{"code_sha256":"different","lanes":{"a1":{"code_sha256":digest},
                                                          lane_id:{"provider":"aws","slots":0}}})
    write(root/"relay.json",{"lanes":{}})
    class Aws(FakeAWS):
        def __init__(self,cli,profile,region):
            super().__init__(1)
            self.profile,self.region=profile,region
        def __call__(self,service,op,*args,**kw):
            if service=="sts":
                return {"Account":"123456789012"}
            if service=="billing":
                return {"credits":[{"creditStatus":"ENABLED","applicableProductNames":["Amazon Elastic Compute Cloud"],
                          "startDate":"2020-01-01T00:00:00Z","endDate":"2030-01-01T00:00:00Z",
                          "estimatedAmount":{"currencyCode":"USD","currencyAmount":"112.31"}}]}
            if op == "run-instances" and lane_id == "a3":
                template = json.loads(args[args.index("--launch-template") + 1])
                if template["LaunchTemplateId"] == "lt-test":
                    raise AwsError("primary exhausted", "InsufficientInstanceCapacity")
            return super().__call__(service,op,*args)
    def run(root,release,argv,**kwargs):
        assert release==deploy
        write(Path(argv[argv.index("--config")+1]),{"lane":lane_id,"region":"test-region",
            "launch_template":"lt-test","template_version":"1","s3_workspace":"s3://example/study"})
        write(Path(argv[argv.index("--report")+1]),{"account":"123456789012","projected_worker_usd_hr":1.04,
                 "free_quota_slots":2, "availability_zone":"primary", "subnet":"subnet-primary"})
    monkeypatch.setattr(join,"Aws",Aws)
    monkeypatch.setattr(join,"available_slots",lambda *_: {"free_quota_slots":1})
    def alternatives(aws, base, report, *, requested):
        yield {**base, "launch_template":"lt-alternate", "subnet":"subnet-b", "availability_zone":"alternate"}
    monkeypatch.setattr(join, "a3_zone_configs", alternatives)
    class BeforeNoon(datetime):
        @classmethod
        def now(cls, tz):
            return datetime(2026, 12, 6, 20, 0, tzinfo=tz)
    monkeypatch.setattr(join,"datetime",BeforeNoon)
    monkeypatch.setattr(join,"command",run)
    args=Namespace(lane=lane_id,root=root,release=None,credit_usd=150.,other_commitments_usd=0.,
                   profile="test",slots=None,region="test-region",aws_cli="aws",subnet=None)
    join.join(args)
    lane=json.loads((root/"config.json").read_text())["lanes"][lane_id]
    assert lane["slots"]==1 and lane["credit_cap_usd"]==112.31
    assert lane["release_path"]==str(deploy) and lane["code_sha256"]==digest
    assert json.loads((root/"relay.json").read_text())["lanes"][lane_id]["uri"]=="s3://example/study"
    receipt = json.loads((root/"noon"/(lane_id + ".json")).read_text())
    assert receipt["status"]=="verified"
    if lane_id == "a3":
        worker_cfg = json.loads(Path(lane["aws_config"]).read_text())
        assert worker_cfg["launch_template"] == "lt-alternate" and worker_cfg["availability_zone"] == "alternate"
        assert json.loads((root/"a3.json").read_text())["launch_template"] == "lt-test"
        assert json.loads(Path(receipt["evidence"]).read_text())["launch_template"] == worker_cfg["launch_template"]
    monkeypatch.setattr(join,"command",lambda *a,**k:pytest.fail("idempotent retry launched more work"))
    join.join(args)
