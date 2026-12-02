"""Cancel one accepted full-model call that still has no worker after four minutes.

Run locally with the Modal SDK. By default this only reports status. Pass
--cancel to claim the worker's exclusive ownership record and request cancellation.
"""

import argparse
import json
from pathlib import Path
import time

import modal
from modal.types import InputStatus

from scripts import modal_full_model as runner

MIN_AGE = 240
TERMINAL = {InputStatus.FAILURE, InputStatus.INIT_FAILURE, InputStatus.TIMEOUT, InputStatus.TERMINATED}


def accepted_call(log, call_id):
    matches = []
    for line in log.read_text(errors='replace').splitlines():
        if not line.startswith('{') or call_id not in line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if obj.get('call_id') == call_id and 'reservation' in obj:
            matches.append(obj['reservation'])
    if len(matches) != 1:
        raise ValueError('Expected exactly one accepted call and reservation in the launcher log')
    return matches[0]


def input_status(call, call_id):
    graph = call.get_call_graph()
    if (len(graph) != 1 or graph[0].function_call_id != call_id or graph[0].children or
            graph[0].function_name.split('.')[-1] != 'run_panel'):
        raise RuntimeError('Expected exactly one full-model worker input')
    return graph[0]


def settle(log, call_id, cancel):
    if modal.Workspace.from_context().hydrate().name != 'acarmi':
        raise RuntimeError('Expected the acarmi workspace')
    reservation = accepted_call(log, call_id)
    ns = reservation['namespace']
    if runner.record(ns,'reservation.json') != reservation:
        raise ValueError('This accepted call does not match the durable reservation')
    existing = runner.record(ns,'receipt.json')
    if existing is not None:
        return dict(call_id=call_id, status=existing['status'], settled=True)
    call = modal.FunctionCall.from_id(call_id)
    owner = runner.record(ns,'owner.json')
    info = input_status(call, call_id)
    age = time.time() - reservation['submitted_epoch']
    observation = dict(call_id=call_id, provider_status=info.status.name, task_id=info.task_id,
                       owner=owner, age_seconds=age, settled=False)
    if not cancel:
        return observation
    if owner is not None:
        if owner.get('fence') != 'cancel-before-worker' or owner.get('call_id') != call_id:
            raise RuntimeError('Worker already owns this attempt. Cancellation refused.')
    else:
        if info.task_id or (info.status not in TERMINAL and
                (info.status != InputStatus.PENDING or age < MIN_AGE)):
            raise RuntimeError('Expected an unassigned terminated call or a pending call aged >= 240s')
        # Atomic server-side create-only upload. run_panel claims the very same name
        # ahead of its try/finally and all model work. Only one side can win this race.
        runner.put_json(ns, 'owner.json', dict(fence='cancel-before-worker', call_id=call_id,
                        input_id=info.input_id, fenced_utc=runner.utc()))
    if info.status == InputStatus.PENDING:
        call.cancel(terminate_containers=True)
    end = time.monotonic()+60
    while True:
        info = input_status(call, call_id)
        if info.status in TERMINAL:
            break
        if info.status != InputStatus.PENDING or time.monotonic() >= end:
            raise RuntimeError(f'Cancellation not confirmed ({info.status.name}); reservation remains unsettled')
        time.sleep(2)
    elapsed = max(0., time.time()-reservation['submitted_epoch'])
    upper_seconds = min(elapsed, runner.STARTUP + reservation['timeout_seconds']) + runner.TEARDOWN
    receipt = {**reservation, 'call_id':call_id, 'status':'stopped', 'error':'Cancelled while queued',
               'cancelled_utc':runner.utc(), 'input_id':info.input_id, 'terminal_status':info.status.name,
               'terminal_task_id':info.task_id, 'worker_seconds':None, 'worker_usd':None,
               'cost_upper_usd':upper_seconds*reservation['hourly_usd']/3600 + runner.MARGIN_USD,
               'cost_basis':'Submission to terminal status, bounded by startup + execution timeout, plus termination and network reserve. Worker duration was unobserved.'}
    try:
        runner.put_json(ns,'receipt.json',receipt)
    except FileExistsError:
        saved = runner.record(ns,'receipt.json')
        if not saved or saved.get('call_id') != call_id or saved.get('error') != receipt['error']:
            raise
        receipt = saved
    return dict(call_id=call_id, terminal_status=info.status.name, cost_upper_usd=receipt['cost_upper_usd'], settled=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--call-id', required=True)
    parser.add_argument('--launch-log', type=Path, required=True)
    parser.add_argument('--cancel', action='store_true')
    args = parser.parse_args()
    print(json.dumps(settle(args.launch_log, args.call_id, args.cancel), indent=2))
