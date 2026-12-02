"""Exercise the real one-batch decision and panel exclusion without a Modal worker."""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

pytest.importorskip('modal')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import modal_full_model as runner


def pilot():
    return dict(gradient_bytes=2_400_000_000,
                calibration=dict(tile_width=8192,fp64_tile_seconds={'cpu':.006,'cuda':.004},
                                 disk_read_bytes_per_second=530e6, disk_write_bytes_per_second=500e6),
                phase_seconds=dict(setup=1, candidate=18, reference=54, gram=12, accumulate=6),
                n_nonempty=dict(candidate=[12]*8), n_successes=dict(candidate=[20]*8, reference=[30]*8))


def test_reservation_includes_quoted_resources_and_retirement():
    rate = runner.hourly_rate(dict(gpu_hour_cost_a10g='1.10', cpu_hour_cost='.04730',
                                    mem_gib_hour_cost='.008'))
    assert rate == pytest.approx(2.4356)
    for prior in (0., 25., 49.):
        seconds = runner.seconds_available(prior, rate)
        assert prior + (seconds + runner.STARTUP + runner.TEARDOWN)*rate/3600 + runner.MARGIN_USD <= 50.
    with pytest.raises(RuntimeError):
        runner.seconds_available(49.999, rate)


def test_projection_accounts_for_second_panel_and_larger_groups():
    rec = pilot()
    first = runner.projection('discovery', rec, 110, 2.4, 0, 96, .008)
    second = runner.projection('confirmation', rec, 110, 2.4, 2., 96, .008)
    assert first['registered_projected_usd']/2 == pytest.approx(second['registered_projected_usd']-2)
    assert first['extension_projected_usd'] == second['extension_projected_usd'] > 0
    assert first['projected_usd'] == first['registered_projected_usd'] + first['extension_projected_usd']
    assert first['extension']['per_panel_seconds_before_25pct_margin']['cross_batch_gram'] > 0
    rec['n_nonempty']['candidate'][5] = 28
    assert runner.projection('discovery', rec, 110, 2.4, 0, 96, .008)['projected_usd'] > first['projected_usd']
    rec['n_successes']['reference'][0] = 0
    with pytest.raises(RuntimeError):
        runner.projection('discovery', rec, 110, 2.4, 0, 96, .008)


@pytest.mark.parametrize('rate,expected_steps', [(1.1, ['pilot', 'calibrate', 'finish']), (150, ['pilot','calibrate'])])
def test_worker_reuses_first_batch_only_under_cap(monkeypatch, rate, expected_steps):
    records, phases, payload = {}, [], {'pack.json': b'{}'}
    def step(phase, pack, scratch, output, deadline, cpu):
        assert cpu == 2
        phases.append(phase)
        if phase == 'pilot':
            (scratch/'pilot.json').write_text(json.dumps(pilot()))
            (scratch/'batch0').write_text('saved')
        elif phase == 'calibrate':
            output.write_text(json.dumps(pilot()['calibration']))
        else:
            assert (scratch/'batch0').read_text() == 'saved'
            output.mkdir()
            (output/'summary.json').write_text('{"panel":"discovery"}')
    monkeypatch.setattr(runner, 'run_step', step)
    monkeypatch.setattr(runner.matrix, '_gpu_name', lambda: 'NVIDIA A10')
    monkeypatch.setattr(runner.shutil, 'disk_usage', lambda _: SimpleNamespace(free=200*1024**3))
    monkeypatch.setattr(runner, 'put_json', lambda p,n,r: records.update({n:r}))
    monkeypatch.setattr(runner, 'put_bytes', lambda *a: None)
    monkeypatch.setattr(runner, 'source_hashes', lambda _: {'model.py':'digest'})
    reservation = dict(panel='discovery',cpu=2, hourly_usd=rate, input_sha256=runner.hashes(payload),
                       required_gpu='NVIDIA A10', memory_gib=96, ram_gib_hourly_usd=.008,
                       source_sha256={'model.py':'digest'}, deadline=time.time()+3600,
                       prior_usd=0., submitted_epoch=time.time())
    if rate == 150:
        with pytest.raises(RuntimeError, match='projection exceeds'):
            runner.run_panel.local('discovery', payload, reservation)
        assert records['receipt.json']['status'] == 'stopped'
    else:
        runner.run_panel.local('discovery', payload, reservation)
        assert records['receipt.json']['status'] == 'complete'
    assert phases == expected_steps
    assert records['pilot.json']['projection']['proceed'] == (rate != 150)


def test_confirmation_gate_precedes_local_pack_read(monkeypatch):
    monkeypatch.setattr(runner.modal.Workspace, 'from_context',
                        lambda: SimpleNamespace(hydrate=lambda: SimpleNamespace(name='acarmi')))
    monkeypatch.setattr(runner, 'attempt_history', lambda: {})
    with pytest.raises(RuntimeError, match='Complete discovery'):
        runner.main('confirmation', '/missing')


def test_named_attempts_retain_first_receipt_and_stop_after_completion():
    stopped = dict(panel='discovery', status='stopped')
    with pytest.raises(RuntimeError, match='previously stopped'):
        runner.attempt_namespace('discovery', 'aws-replay', False, {})
    history = {'discovery': stopped}
    assert runner.attempt_namespace('discovery', 'aws-replay', False, history) == 'discovery/attempts/aws-replay'
    assert runner.attempt_namespace('discovery', 'rms-diagnostic', True, history).endswith('/rms-diagnostic')
    with pytest.raises(ValueError):
        runner.attempt_namespace('discovery','../bypass',False,history)
    with pytest.raises(ValueError):
        runner.attempt_namespace('confirmation','rms-diagnostic',True,history)
    history['discovery/attempts/rms-diagnostic'] = dict(panel='discovery', status='complete', diagnostic=True)
    assert runner.attempt_namespace('discovery', 'aws-replay', False, history).endswith('/aws-replay')
    history['discovery/attempts/aws-replay'] = dict(panel='discovery', status='complete')
    with pytest.raises(RuntimeError, match='already complete'):
        runner.attempt_namespace('discovery', 'another-run', False, history)


def test_history_fails_closed_on_active_worker_or_terminal_budget_stop(monkeypatch):
    namespace = 'discovery/attempts/aws-replay'
    reservation = SimpleNamespace(path=f'{runner.PREFIX}/{namespace}/reservation.json')
    monkeypatch.setattr(runner, 'volume', SimpleNamespace(listdir=lambda *a,**k: [reservation]))
    monkeypatch.setattr(runner, 'record', lambda *a: None)
    with pytest.raises(RuntimeError, match='active reservation'):
        runner.attempt_history()
    monkeypatch.setattr(runner, 'record', lambda *a: {'status':'stopped', 'budget_stop':True})
    with pytest.raises(RuntimeError, match='Budget stop'):
        runner.attempt_history()


def test_diagnostic_timeout_includes_full_startup_and_term_margins():
    rate = runner.hourly_rate({'gpu_hour_cost_a10g':1.1,'cpu_hour_cost':.0473,
                              'mem_gib_hour_cost':.008}, runner.COMPACT_CPU, runner.COMPACT_RAM)
    duration = runner.seconds_available(.16063, rate, diagnostic=True)
    cost = (duration + runner.STARTUP + runner.TEARDOWN)*rate/3600 + runner.MARGIN_USD
    assert 0 < duration < 600 and cost <= runner.DIAGNOSTIC_CAP


def test_hardware_stop_precedes_replay_and_model_verification(monkeypatch):
    records = {}
    monkeypatch.setattr(runner, 'put_json', lambda panel,name,r: records.update({name:r}))
    monkeypatch.setattr(runner.matrix, '_gpu_name', lambda: 'NVIDIA A10G')
    monkeypatch.setattr(runner, 'source_hashes', lambda *a: pytest.fail('model code read'))
    monkeypatch.setattr(runner, 'run_step', lambda *a: pytest.fail('worker started replay'))
    reservation = dict(namespace='discovery/attempts/source-gpu', required_gpu='NVIDIA A10',
                       submitted_epoch=time.time(), deadline=time.time()+3600, hourly_usd=4.2623)
    with pytest.raises(RuntimeError, match='Stopped before replay'):
        runner.run_panel.local('discovery', {}, reservation)
    assert records['receipt.json']['hardware_stop']
    assert records['receipt.json']['gpu'] == 'NVIDIA A10G'
    assert not records['receipt.json'].get('budget_stop')


@pytest.mark.parametrize('error,settled', [(runner.modal.exception.InvalidError('invalid region'), True),
                                          (ConnectionError('transport interrupted'), False)])
def test_spawn_settles_only_an_explicit_rejection(monkeypatch, error, settled):
    calls, receipts = [], []
    def options(**kwargs):
        calls.append(kwargs)
        raise error
    monkeypatch.setattr(runner, 'run_panel', SimpleNamespace(with_options=options))
    monkeypatch.setattr(runner,'put_json',lambda *a: receipts.append(a))
    with pytest.raises(type(error)):
        runner.spawn_reserved('discovery',{},dict(cpu=12,memory_gib=96,region=None,gpu_request='A10',timeout_seconds=90,
                              namespace='discovery/attempts/east'))
    assert 'region' not in calls[0]
    assert calls[0]['gpu'] == 'A10'
    assert bool(receipts) == settled
    if settled:
        assert receipts[0][2]['worker_usd'] == 0
        assert receipts[0][2]['status'] == 'stopped'


def test_compact_scientific_pilot_uses_two_threads_without_larger_worker_env(monkeypatch,tmp_path):
    envs = []
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a,**kw: envs.append(kw['env']))
    runner.run_step('pilot', tmp_path, tmp_path, tmp_path, time.time()+10, 2)
    assert {envs[0][k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')} == {'2'}


@pytest.mark.parametrize('variable', [None, '1'])
def test_scientific_replay_inherits_tf32_environment(monkeypatch, tmp_path, variable):
    envs = []
    if variable is None:
        monkeypatch.delenv('NVIDIA_TF32_OVERRIDE', raising=False)
    else:
        monkeypatch.setenv('NVIDIA_TF32_OVERRIDE', variable)
    monkeypatch.setattr(runner.subprocess, 'run', lambda *a, **kw: envs.append(kw['env']))
    runner.run_step('finish', tmp_path, tmp_path, tmp_path, time.time()+10, 12)
    assert envs[0].get('NVIDIA_TF32_OVERRIDE') == variable


def test_compact_main_reserves_and_requests_matrix_cpu_memory_and_rate(monkeypatch):
    submitted = []
    monkeypatch.setattr(runner.modal.Workspace, 'from_context',
                        lambda: SimpleNamespace(hydrate=lambda:SimpleNamespace(name='acarmi')))
    monkeypatch.setattr(runner, 'attempt_history', lambda: {})
    monkeypatch.setattr(runner, 'select_pack', lambda *a: {})
    monkeypatch.setattr(runner, 'metered', lambda: 0.)
    monkeypatch.setattr(runner, 'source_hashes', lambda *_: {})
    rates = json.dumps(dict(gpu_hour_cost_a10g='1.1',cpu_hour_cost='.0473',mem_gib_hour_cost='.008'))
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda cmd,**k: rates if cmd[0]=='modal' else 'head')
    monkeypatch.setattr(runner, 'reserve', lambda ns,r,slot: submitted.append(r))
    class Halt(Exception): pass
    def options(**kwargs):
        assert kwargs['cpu'] == (2,2) and kwargs['memory'] == (16384,16384)
        assert 'region' not in kwargs and kwargs['gpu'] == 'A10'
        raise Halt()
    monkeypatch.setattr(runner, 'run_panel', SimpleNamespace(with_options=options))
    with pytest.raises(Halt):
        runner.main('discovery','unused',compact=True)
    rec, = submitted
    assert rec['compact'] and rec['required_gpu'] == 'NVIDIA A10'
    assert rec['hourly_usd']==pytest.approx(1.3226)
