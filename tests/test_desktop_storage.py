import json
from viewbeyond.run_diagnostics import RunDiagnostics


def test_tracking_starts_replace_summary_and_do_not_create_traces(tmp_path):
    path = tmp_path/'desktop-latest/tracking.json'
    diagnostics = RunDiagnostics(path)
    assert not path.parent.exists()
    for run in range(100):
        diagnostics.start(run, {'slider': run})
        if run % 2 == 0:
            diagnostics.summary('face', {'processed': 123})
        diagnostics.summary('eye', {'calibration_attempts':2, 'calibrations':[{'attempt':1},{'attempt':2}]})
        diagnostics.finish(run + 1, {'slider': run + 1})
    report = json.loads(path.read_text())
    assert report['eye']=={'calibration_attempts':2,'calibrations':[{'attempt':2}]}
    assert report['settings_revision']==100 and report['controls']=={'slider':100}
    assert 'face' not in report and 'stopped' in report
    assert list(path.parent.iterdir())==[path]
    assert path.stat().st_size < 512


def test_requested_trace_is_replaced_and_interrupted_write_keeps_prior_trace(tmp_path):
    diagnostics = RunDiagnostics(tmp_path/'tracking.json')
    diagnostics.trace([{'sample':1}, {'sample':2}])
    diagnostics.trace([{'sample':3}])
    target = tmp_path/'eye-controls.jsonl'
    assert json.loads(target.read_text())=={'sample':3}
    import pytest
    with pytest.raises(ValueError):
        diagnostics.trace([{'sample':float('nan')}])
    assert json.loads(target.read_text())=={'sample':3}
    assert list(tmp_path.iterdir())==[target]
