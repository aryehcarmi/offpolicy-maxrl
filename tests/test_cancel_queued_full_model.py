import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

pytest.importorskip('modal')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cancel_queued_full_model as cancel


@pytest.mark.parametrize('initial', ['owned','early','race','queued','uncertain','extension-queued','extension-wait'])
def test_cancel_reserves_worker_ownership_and_requires_termination(monkeypatch, tmp_path, initial):
    call_id = 'fc-test'
    ns = 'discovery/attempts/queue'
    rec = dict(namespace=ns, timeout_seconds=1000, submitted_epoch=time.time()-(5 if initial=='early' else 300),
               hourly_usd=4.)
    if initial.startswith('extension-'):
        rec.update(namespace='extension/'+ns, phase='extension', devices=2)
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
        return [SimpleNamespace(function_name='modal_full_model_batches.worker' if initial.startswith('extension-') else 'module.run_panel',function_call_id=call_id,
                    task_id='',input_id='in-test',children=[],
                    status=cancel.InputStatus.TERMINATED if cancelled else cancel.InputStatus.PENDING)]
    monkeypatch.setattr(cancel.modal.Workspace, 'from_context',
                        lambda: SimpleNamespace(hydrate=lambda:SimpleNamespace(name='acarmi')))
    monkeypatch.setattr(cancel.modal.FunctionCall,'from_id',
                        lambda _:SimpleNamespace(get_call_graph=graph,cancel=cancel_call))
    monkeypatch.setattr(cancel.runner,'record',lambda _,k:store.get(k))
    monkeypatch.setattr(cancel.runner,'put_json',write)
    if initial in ('queued','extension-queued'):
        assert cancel.settle(log,call_id,True)['settled']
        assert cancelled
        assert store['receipt.json']['cost_upper_usd'] > 0.
        assert not store['receipt.json'].get('budget_stop')
    else:
        with pytest.raises((RuntimeError,FileExistsError,ConnectionError)):
            cancel.settle(log,call_id,True,720 if initial=='extension-wait' else 240)
        assert not cancelled
        assert 'receipt.json' not in store


@pytest.mark.parametrize('devices, module, name, valid', [
    (1,'scripts','modal_full_model_extension.worker',True),
    (4,'scripts','modal_full_model_batches.worker',True),
    (2,'scripts.modal_full_model_batches','worker',True),
    (2,'scripts','modal_full_model_extension.worker',False),
    (2,'scripts','paired.worker',False),
    (2,'scripts','run_panel',False),
])
def test_extension_matches_accepted_function(devices, module, name, valid):
    info=SimpleNamespace(function_name=name,module_name=module,function_call_id='fc-x',children=[])
    call=SimpleNamespace(get_call_graph=lambda:[info])
    reservation=dict(phase='extension',namespace='extension/discovery',devices=devices)
    if valid:
        assert cancel.input_status(call,'fc-x',reservation) is info
    else:
        with pytest.raises(RuntimeError,match='does not match'):
            cancel.input_status(call,'fc-x',reservation)
