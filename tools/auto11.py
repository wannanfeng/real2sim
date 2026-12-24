"""Development calibration for all ten measured press trajectories on Isaac lane 3.

Run python -m tools.auto11 from the project root with a ready press3 worker.
The trial prefix is a namespace only. This uses each full recording twice.
"""
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean
import math
from time import monotonic, sleep
from experiments.io import load, write, sha, digest
from tools import try11
from v11 import fit_press, evidence, press, metric, strict

OUT = try11.RUN / 'sweep'
WORKER = try11.RUN / 'runtime' / 'press3'
PLAN = dict(episodes=evidence.TASKS[17], task=17,
            scope='Per-trajectory development, no held-out claim.',
            sequence=['fit_press.propose(ep)', 'try11.run(17,ep,initial)',
                      'fit_press.refine(ep,initial_folder)', 'try11.run(17,ep,refined)'],
            selection=['Maximize CRF-v3.1 passes per episode (0 or 1)',
                       'Minimize largest excess of any registered peak stroke over 5.5 mm',
                       'Maximize CRF-v3.1', 'Choose initial on an exact tie'],
            fitter_sha256=sha(fit_press.__file__))


def trial(ep, stage):
    return f'blind-{ep}-{stage[0]}'


def folder(ep, stage):
    return try11.RUN / 'press' / trial(ep, stage)


def estimate(ep, stage):
    root = OUT / str(ep)
    candidate = root / f'{stage}.json'
    report = root / f'{stage}-report.json'
    if not candidate.exists():
        if stage == 'initial':
            [model], result = fit_press.propose(ep)
        else:
            [model], result = fit_press.refine(ep, folder(ep, 'initial'))
        write(report, result)
        write(candidate, model)
    model = load(candidate)
    if digest(model) != load(report)['environment_sha256']:
        raise ValueError('Stored fit and report differ')
    return model


def solve(ep, stage, model):
    path = folder(ep, stage)
    if not (path / 'verdict.json').exists():
        try11.run(17, ep, model, trial(ep, stage), lane=3)
    if load(path / 'environment.json') != model:
        raise ValueError('Inconsistent trial')
    return path


def run():
    if not (OUT / 'plan.json').exists():
        write(OUT / 'plan.json', PLAN)
    if load(OUT / 'plan.json') != PLAN:
        raise ValueError('Plan or fitter changed')
    episodes = PLAN['episodes']
    with ThreadPoolExecutor(max_workers=1) as pool:
        initial = {ep:pool.submit(estimate, ep, 'initial') for ep in episodes}
        refined = {}
        start = monotonic()
        while not (WORKER / 'ready.json').is_file():
            if monotonic() - start > 600:
                raise TimeoutError(WORKER)
            sleep(.5)
        for ep in episodes:
            solve(ep, 'initial', initial[ep].result())
            refined[ep] = pool.submit(estimate, ep, 'refined')
        for ep in episodes:
            solve(ep, 'refined', refined[ep].result())


def result(ep, stage):
    root = OUT / str(ep)
    path = folder(ep, stage)
    report = load(root / f'{stage}-report.json')
    model = load(root / f'{stage}.json')
    obs = load(path / 'measurement.json')
    rec = load(path / 'receipt.json')['solver']
    row = load(path / 'verdict.json')
    case = press.case(ep)
    proof = row['strict']
    q = strict.source(case['obs'])
    if not (sha(path / 'measurement.json') == rec['measurement']
            and all(sha(path / k) == v for k, v in rec['traces'].items())
            and model == load(path / 'environment.json')
            and report['environment_sha256'] == digest(model) == obs['registration']['environment_sha256']
            and report['source_sha256'] == sha(case['obs']) == proof['obs_sha256']
            and proof['state_sha256'] == strict.signature(q)
            and proof['commands_sha256'] == strict.signature(q[1:])
            and row == metric.evaluate(obs, case)
            and row['strict_verified'] and row['status'] != 'invalid'):
        raise ValueError(f'Invalid record in {path}')
    if stage == 'refined' and report['previous_measurement_sha256'] != sha(folder(ep, 'initial') / 'measurement.json'):
        raise ValueError('Refinement used a different solve')
    presses = row['diagnostics']['presses']
    data = obs['data']['values']
    targets = {s['id']: s['response'][0]['target'] for s in obs['spec']['stages']}
    errors = [k for k in targets if presses[k]['triggered'] != targets[k]]
    peak = max(x['max_stroke_mm'] for x in presses.values())
    limits = [math.hypot(*xy) for xy in report['xy_fit_mm']]
    return dict(trial=path.name, episode=ep, stage=stage, accepted=row['accepted'], status=row['status'],
                score=row['score'], peak_mm=peak, overtravel_mm=round(max(0., peak-5.5), 4),
                failed=row['failed'], invalid=row['invalid'], missing=row['missing'],
                source_issues=row['source_issues'], instruction_supported=obs['spec']['instruction_supported'],
                source_note=obs['spec']['source_note'], attempts=len(targets),
                correct_triggers=len(targets)-len(errors), trigger_errors=errors,
                sequence_match=next(rule['target'] for rule in obs['spec']['goal'] if rule['id']=='sequence') == data['sequence'],
                contact_f1=row['contact_f1'], reset_after_each=data['reset_after_each'],
                max_drift_mm=data['max_base_drift_mm'], max_tilt_deg=data['max_tilt_deg'],
                table_mm=model['table_mm'], xy_offsets_mm=report['xy_fit_mm'],
                xy_at_bound=sum(math.isclose(radius, report['xy_bound_mm']) for radius in limits),
                max_projection_residual_px=max(report['projection']['center_residual_px']),
                strict=proof, physical=row['physical_validation']['status'],
                seconds=rec['seconds'], measurement_sha256=rec['measurement'], verdict_sha256=sha(path/'verdict.json'))


def ranking(row):
    return (int(row['accepted']), -row['overtravel_mm'], row['score'], row['stage']=='initial')


def totals(rows):
    return dict(episodes=len(rows), passed=sum(r['accepted'] for r in rows),
                pass_ids=[r['episode'] for r in rows if r['accepted']],
                strict_verified=sum(r['strict']['verified'] for r in rows),
                max_pad_error_mm=max(r['strict']['max_pad_error_mm'] for r in rows),
                max_rotation_deg=max(r['strict']['max_rotation_deg'] for r in rows),
                mean_score=fmean(r['score'] for r in rows),
                worst_peak_mm=max(r['peak_mm'] for r in rows),
                overtravel_cases=sum(r['overtravel_mm']>0 for r in rows),
                correct_triggers=sum(r['correct_triggers'] for r in rows),
                attempts=sum(r['attempts'] for r in rows),
                matching_sequences=sum(r['sequence_match'] for r in rows),
                contacts_f1_mean=fmean(r['contact_f1'] for r in rows),
                reset_after_each=sum(r['reset_after_each'] for r in rows),
                xy_at_bound=sum(r['xy_at_bound'] for r in rows),
                episodes_at_xy_bound=sum(r['xy_at_bound']>0 for r in rows),
                source_supported=sum(r['instruction_supported'] for r in rows),
                seconds=sum(r['seconds'] for r in rows))


def summarize():
    if load(OUT / 'plan.json') != PLAN:
        raise ValueError('Plan or fitter changed')
    rows = []
    for ep in PLAN['episodes']:
        a, b = (result(ep, stage) for stage in ('initial', 'refined'))
        selected = max((a, b), key=ranking)
        rows.append(dict(episode=ep, initial=a, refined=b, selected=selected['stage']))
        print(ep, a['score'], b['score'], selected['stage'], selected['accepted'], selected['failed'],
              selected['source_issues'])
    summary = {s:totals([r[r['selected'] if s=='selected' else s] for r in rows])
               for s in ('initial', 'refined', 'selected')}
    print(summary)
    data = dict(plan=PLAN, aggregate=summary, results=rows)
    path = OUT / 'summary.json'
    if not path.exists():
        write(path, data)
    if load(path) != data:
        raise ValueError('Summary changed')
    return data


if __name__ == '__main__':
    run()
    summarize()
    (WORKER / 'stop').touch()
