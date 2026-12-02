import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

pytest.importorskip('modal')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cancel_queued_full_model as cancel


@pytest.mark.parametrize('initial', ['owned','early','race','queued','uncertain'])
def test_cancel_reserves_worker_ownership_and_requires_termination(monkeypatch, tmp_path, initial):
    call_id = 'fc-test'
    ns = 'discovery/attempts/queue'
    rec = dict(namespace=ns, timeout_seconds=1000, submitted_epoch=time.time()-(5 if initial=='early' else 300),
               hourly_usd=4.)
    log = tmp_path/'launch.log'
    log.write_text(json.dumps({'call_id':call_id,'reservation':rec}))
    store = {'reservation.json':rec}
    if initial=='owned':
        store['owner.json']={'call_id':call_id}
    cancelled = []
    def write(_,name,data):
        if initial=='race' and name=='owner.json':
            raise FileExistsError('worker won')
        store[name]=data
    def cancel_call(**opts):
        if initial=='uncertain':
            raise ConnectionError()
        cancelled.append(opts)
    def graph():
        return [SimpleNamespace(function_name='module.run_panel',function_call_id=call_id,
                    task_id='',input_id='in-test',children=[],
                    status=cancel.InputStatus.TERMINATED if cancelled else cancel.InputStatus.PENDING)]
    monkeypatch.setattr(cancel.modal.Workspace, 'from_context',
                        lambda: SimpleNamespace(hydrate=lambda:SimpleNamespace(name='acarmi')))
    monkeypatch.setattr(cancel.modal.FunctionCall,'from_id',
                        lambda _:SimpleNamespace(get_call_graph=graph,cancel=cancel_call))
    monkeypatch.setattr(cancel.runner,'record',lambda _,k:store.get(k))
    monkeypatch.setattr(cancel.runner,'put_json',write)
    if initial=='queued':
        assert cancel.settle(log,call_id,True)['settled']
        assert cancelled
        assert store['receipt.json']['cost_upper_usd'] > 0.
        assert not store['receipt.json'].get('budget_stop')
    else:
        with pytest.raises((RuntimeError,FileExistsError,ConnectionError)):
            cancel.settle(log,call_id,True)
        assert not cancelled
        assert 'receipt.json' not in store
