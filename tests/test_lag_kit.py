from argparse import Namespace
import json
from pathlib import Path
import subprocess
from threading import Event

from maxrl.lag_ops_worker import write_json
from scripts import lag_kit_actions as actions
from scripts import lag_kit_launcher as launcher


def test_newly_verified_late_lane_waits_for_hub_to_replace_empty_plan(tmp_path):
    summary = {"at": "2026-12-07T18:35:00+00:00", "final": {"a3": True}, "jobs": {}}
    receipt = {"status": "verified", "slots": 2, "verified_at": "2026-12-07T18:28:00+00:00"}
    write_json(tmp_path / "portable-summary.json", summary)
    write_json(tmp_path / "noon/a3.json", receipt)
    assert actions.awaiting_late_plan(tmp_path)
    for change in ({"jobs": {"cd-101-F32": {"status": "complete"}}},
                   {"at": "2026-12-07T19:00:00+00:00"}):
        write_json(tmp_path / "portable-summary.json", {**summary, **change})
        assert not actions.awaiting_late_plan(tmp_path)
    write_json(tmp_path / "portable-summary.json", summary)
    write_json(tmp_path / "noon/a3.json", {**receipt, "status": "unavailable", "slots": 0})
    assert not actions.awaiting_late_plan(tmp_path)


def args(**overrides):
    defaults = dict(
        command="start",
        profile="aws-test",
        region="us-east-1",
        modal_profile="modal-test",
        aws_credit=None,
        modal_credit=None,
        invitation=None,
    )
    return Namespace(**{**defaults, **overrides})


def test_concurrent_provider_checks_and_early_receipts(tmp_path, monkeypatch):
    root = tmp_path / "study with spaces" / "controller"
    write_json(
        root / "config.json",
        {"code_sha256": "a" * 64, "lanes": {"a1": {"code_sha256": "b" * 64}}},
    )
    (root / "aws-release.path").write_text("staged")
    prompts = []
    monkeypatch.setattr("builtins.input", lambda q: prompts.append(q) or "100")
    browser_open = Event()
    aws_registered = Event()
    published = []

    def modal_login(*a):
        assert len(prompts) == 2
        browser_open.set()
        assert aws_registered.wait(5)
        raise subprocess.CalledProcessError(5, "modal")

    def execute(py, env, project, module, *params):
        assert len(prompts) == 2
        if module == "scripts.lag_portable_control":
            states = {
                p.stem: json.loads(p.read_bytes())["status"]
                for p in (root / "noon").glob("*.json")
            }
            published.append(states)
            if states.get("a2") == "verified":
                aws_registered.set()
        elif module == "scripts.lag_ops_join":
            lane = params[params.index("--lane") + 1]
            assert lane == "a2" and browser_open.wait(5)
            write_json(
                root / "noon/a2.json",
                {"status": "verified", "declared_credit_usd": 100},
            )
        else:
            assert (
                module == "scripts.lag_portable_artifacts"
                and params[params.index("--lane") + 1] == "a2"
            )

    monkeypatch.setattr(actions, "modal_login", modal_login)
    monkeypatch.setattr(actions, "execute", execute)

    def approve():
        assert len(prompts) == 2
        assert browser_open.wait(5)

    errors = actions.register_lanes(
        args(),
        {"lanes": ["m3", "a2"]},
        tmp_path / "python",
        "aws",
        {},
        tmp_path,
        root,
        enroll=approve,
    )
    assert list(errors) == ["m3"]
    assert published[0] == {"a2": "verified"} and published[-1] == {
        "a2": "verified",
        "m3": "unavailable",
    }
    unavailable = json.loads((root / "noon/m3.json").read_bytes())
    assert unavailable["slots"] == 0 and unavailable["code_sha256"] == "a" * 64


def test_zero_credit_is_published_without_provisioning(tmp_path, monkeypatch):
    root = tmp_path / "controller"
    write_json(
        root / "config.json",
        {"code_sha256": "a" * 64, "lanes": {"a1": {"code_sha256": "b" * 64}}},
    )
    (root / "aws-release.path").touch()
    calls = []
    monkeypatch.setattr(
        actions,
        "execute",
        lambda py, env, project, module, *params: calls.append(module),
    )
    errors = actions.register_lanes(
        args(aws_credit=0), {"lanes": ["a3"]}, "python", "aws", {}, tmp_path, root
    )
    assert errors == {"a3": "No eligible credit declared"}
    assert calls == ["scripts.lag_portable_control"]
    receipt = json.loads((root / "noon/a3.json").read_bytes())
    assert receipt["status"] == "unavailable" and receipt["code_sha256"] == "b" * 64


def test_aws_console_login_uses_the_selected_profile_and_browser_mode(monkeypatch):
    calls = []
    who = {"Account": "000000000001"}

    def run(argv, **kwargs):
        calls.append(argv)
        rc = 255 if len(calls) == 1 else 0
        return subprocess.CompletedProcess(argv, rc, json.dumps(who), "")

    monkeypatch.setattr(subprocess, "run", run)
    config = args(remote=True, sso=False)
    assert launcher.identity(Path("/a path/aws"), config, {}) == who
    assert calls[1] == [
        "/a path/aws",
        "--profile",
        "aws-test",
        "--region",
        "us-east-1",
        "login",
        "--remote",
    ]
    assert calls[2][5:7] == ["sts", "get-caller-identity"]


def test_login_keeps_aws_enrollment_when_optional_modal_signin_fails(
    tmp_path, monkeypatch
):
    from scripts import lag_portable_access as access

    root = tmp_path / "controller"
    joined = []
    monkeypatch.setattr(access, "setup", lambda *a: {})
    monkeypatch.setattr(
        access, "request", lambda *a: joined.append(a) or {"pairing_code": "ABC"}
    )

    def fail(*a):
        raise subprocess.CalledProcessError(1, "modal")

    monkeypatch.setattr(actions, "modal_login", fail)
    actions.account_actions(
        args(command="login"),
        {"lanes": ["m3", "a2"], "hub": {}, "invite_filename": "i.json"},
        "python",
        "aws",
        {},
        tmp_path,
        root,
    )
    assert len(joined) == 1


def test_one_zip_only_start_waits_for_approval_and_frozen_setup_then_supervises(
    tmp_path, monkeypatch
):
    from scripts import lag_portable_access as access

    root = tmp_path / "controller"
    events = []

    def request(cfg, lanes, state, invitation):
        assert invitation is None
        events.append("request")
        write_json(state, {"created": actions.time.time()})
        return {"status": "awaiting-approval", "pairing_code": "ABC"}

    def status(cfg, state):
        events.append("status")
        if events.count("status") == 1:
            return {"status": "awaiting-approval"}
        return {"status": "paired", "exchanges": {"a3": {"root": "local"}}}

    def execute(py, env, project, module, *params):
        assert json.loads((root / "portable.json").read_bytes())["stores"]["a3"] == {
            "root": "local"
        }
        events.append(module)
        if module == "scripts.lag_portable_artifacts" and events.count(module) == 1:
            raise subprocess.CalledProcessError(75, "setup")

    monkeypatch.setattr(access, "setup", lambda *a: {})
    monkeypatch.setattr(access, "request", request)
    monkeypatch.setattr(access, "status", status)
    monkeypatch.setattr(actions.time, "sleep", lambda n: events.append("wait"))
    monkeypatch.setattr(actions, "execute", execute)
    monkeypatch.setattr(actions, "supervise", lambda root: events.append("supervise"))
    actions.account_actions(
        args(foreground=True, aws_credit=100),
        {"lanes": ["a3"], "hub": {}, "invite_filename": "missing.json"},
        "python",
        "aws",
        {},
        tmp_path,
        root,
    )
    assert events == [
        "request",
        "status",
        "wait",
        "status",
        "scripts.lag_portable_artifacts",
        "wait",
        "scripts.lag_portable_artifacts",
        "scripts.lag_ops_join",
        "scripts.lag_portable_control",
        "supervise",
    ]
