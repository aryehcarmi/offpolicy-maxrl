"""Render the preregistered full-model check from its verified panel summaries."""
import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/mechanism/full-model'
SETS = {'final_rmsnorm': 'Final RMSNorm gain', 'all': 'All parameters',
        'attention': 'Attention', 'mlp': 'MLP'}
METHODS = {'count': 'Count', 'snis': 'SNIS', 'uncorrected': 'Uncorrected',
           'assigned': 'Count × estimated multiplier', 'shuffled': 'Shuffled multipliers',
           'difficulty': 'Difficulty only', 'known_t': 'Known t (benchmark)'}
METRICS = {'raw_batch_error': 'Raw batch error', 'scaled_batch_error': 'Batch error with the frozen scalar',
           'raw_over_uncorrected': 'Raw batch error divided by Uncorrected’s',
           'cosine_of_mean': 'Cosine between the mean batch update and the reference'}
BATCHES = [0, 9, 18, 27, 36, 45, 54, 63]


EXTENSION_LABEL = 'all 64 batches, extension of the registered check'
REFIT_LABEL = 'scale refit on each parameter set, exploratory'


def panel_dir(panel, extension):
    return (RESULTS / 'extension' if extension else RESULTS) / panel


def read_panel(panel, extension):
    summary = json.loads((panel_dir(panel, extension) / 'summary.json').read_bytes())
    batches = list(range(64)) if extension else BATCHES
    if summary['panel'] != panel or summary['batches'] != batches:
        raise ValueError(f'Unexpected batch selection in {panel}')
    if extension and summary['protocol'] != EXTENSION_LABEL:
        raise ValueError('Extension requires a distinct protocol label')
    validation = summary['rms_validation']
    if (validation['tolerance'] != 1e-3 or validation['batches_checked'] != batches
            or validation['pairs_checked'] != len(batches)*561
            or not 0 <= validation['max_scaled_error'] <= validation['tolerance']):
        raise ValueError(f'RMSNorm inner-product verification failed for {panel}')
    for name in SETS:
        subset = summary['sets'][name]
        for method in METHODS:
            row = subset['methods'][method]
            for metric in METRICS:
                if not math.isfinite(row[metric]):
                    raise ValueError(f'Undefined {panel} {name} {method} {metric}')
    return summary


def section(summary, extension):
    subsets = [summary['sets'][name] for name in SETS]
    table = ['| Method | ' + ' | '.join(SETS.values()) + ' |', '|---|---:|---:|---:|---:|']
    lines = []
    for metric, title in METRICS.items():
        lines.extend([f'### {title}', ''])
        if extension and metric == 'cosine_of_mean':
            lines.extend(['We report point estimates because resampling batches adds noise to the mean '
                          'update and tends to lower its cosine with the fixed reference.', ''])
        lines.extend(table)
        for method, label in METHODS.items():
            values = []
            for subset in subsets:
                cell = subset['methods'][method]
                formatted = f'{cell[metric]:.7g}'
                if extension and metric != 'cosine_of_mean':
                    low, high = cell['ci95'][metric]
                    if not all(map(math.isfinite, [low, high])) or low > high:
                        raise ValueError(f'Invalid interval for {method} {metric}')
                    formatted += f' [{low:.7g}, {high:.7g}]'
                values.append(formatted)
            lines.append('| ' + ' | '.join([label, *values]) + ' |')
        lines.append('')
    lines.extend(['### Reference split-half cosine', '', table[0].replace('Method', 'Comparison'), table[1],
                  f"| {'Even vs odd groups' if extension else 'Alternating four-batch means'} | " + ' | '.join(
                      f"{s['reference_split_half_cosine']:.7g}" for s in subsets) + ' |'])
    return lines


def refit_table(directory):
    from maxrl.full_model_refit_contrasts import uncorrected_contrasts

    folder = panel_dir('confirmation', True)
    refit = json.loads((folder / 'refit-summary.json').read_bytes())
    if refit['label'] != REFIT_LABEL or refit['panel'] != 'confirmation':
        raise ValueError('Expected the exploratory confirmation refit record')
    subsets = [refit['parameter_sets'][key] for key in SETS]
    scales = os.path.relpath(folder.parent / 'discovery/refit-scales.json', directory)
    estimates = os.path.relpath(folder / 'refit-summary.json', directory)
    moments = os.path.relpath(folder / 'summary.json', directory)
    additional = uncorrected_contrasts(folder, refit)
    contrasts = [refit['parameter_sets'][key]['contrasts'] | additional[key] for key in SETS]
    lines = [f'### {REFIT_LABEL}', '',
             'Each method cell gives its scale fitted on the 64 discovery batches, followed by its scaled '
             'batch error on confirmation and the 95% interval. The discovery batch squared norms and '
             'inner products with the reference determine the nonnegative least-squares fit in '
             '`maxrl.mechanism.fit_scalar`. The paired differences subtract errors within '
             'the same confirmation batch. All intervals use the same 1,000 paired candidate-batch resamples '
             'with the fitted scales and reference held fixed. The shuffled method uses one scale across '
             f'all 20 permutations. [Discovery scales]({scales}) · [Confirmation estimates]({estimates})', '',
             '| Method or paired difference | ' + ' | '.join(SETS.values()) + ' |',
             '|---|---:|---:|---:|---:|']
    for key, label in METHODS.items():
        cells = []
        for subset in subsets:
            row = subset['methods'][key]
            low, high = row['ci95']
            cells.append(f's = {row["scale"]:.6g}<br>{row["scaled_error"]:.7g} [{low:.7g}, {high:.7g}]')
        lines.append('| ' + ' | '.join([label, *cells]) + ' |')
    for key, label in [('count_minus_assigned', 'Count minus assigned'),
                       ('shuffled_minus_assigned', 'Shuffled minus assigned'),
                       ('count_minus_uncorrected', 'Count minus Uncorrected'),
                       ('assigned_minus_uncorrected', 'Assigned minus Uncorrected')]:
        cells = []
        for subset in contrasts:
            row = subset[key]
            low, high = row['ci95']
            cells.append(f'{row["difference"]:+.7g} [{low:+.7g}, {high:+.7g}]')
        lines.append('| ' + ' | '.join([label, *cells]) + ' |')
    lines.extend(['', 'The two comparisons with Uncorrected were added after the first version of this table '
                  f'was read. [Confirmation batch moments]({moments})'])
    return lines


def panel_readme(summary, extension):
    panel = summary['panel']
    dest = panel_dir(panel, extension)
    def link(target):
        return os.path.relpath(ROOT / target, dest)
    name = EXTENSION_LABEL if extension else 'Eight registered batches'
    description = ('All candidate batches from 0 through 63 enter the comparison. The reference averages the '
                   '64 unmasked reference groups. Its halves are the even and odd reference batches.' if extension else
                   'Candidate batches are groups 0, 9, 18, 27, 36, 45, 54 and 63. The reference averages the '
                   'same eight unmasked reference groups. Its halves use {0, 18, 36, 54} and {9, 27, 45, 63}.')
    validation = summary['rms_validation']
    worst = validation['worst_pair']
    uncertainty = (f"Brackets give 95% percentile intervals from {summary['bootstrap']['replicates']:,} paired "
                   f"resamples of the candidate batches (seed `{summary['bootstrap']['seed']}`). Each resample "
                   'holds the reference, puzzle panel, multipliers and scalars fixed. The reference split-half '
                   'cosine is constant under this resampling.' if extension else
                   'The registered eight-batch results are descriptive point estimates.')
    lines = [f'# Full-model check on the {panel} panel', '', name, '',
             f'Column 2 uses induced drift at the pinned, untrained Qwen3-0.6B checkpoint. {description} '
             'Each batch uses eight consecutive draws from each of 32 puzzles. '
             f"[Registered check]({link('results/mechanism/predictions.md')}) · [Study protocol]({link('docs/mechanism-study.md')})", '',
             'Raw error is the mean squared Euclidean distance to the reference across candidate batches. '
             'Scaled error applies the method’s scalar fitted to final-RMSNorm gradients on discovery. The shuffled '
             'control carries each of 20 fixed permutations across all batches, computes its error or cosine, then '
             f"averages these 20 values. [Frozen scales and difficulty ratio]({link('results/mechanism/discovery/frozen.json')})", '',
             'All parameters includes each distinct tensor once, including the shared embedding and output weights. '
             'Attention includes its projections and query/key normalization gains. MLP includes the feedforward '
             f'projections. The final RMSNorm column uses its gain alone. {uncertainty} [Full precision and per-batch checks](summary.json)', '',
             f"The largest norm-scaled RMSNorm error was **{validation['max_scaled_error']:.7g}** across "
             f"{validation['pairs_checked']:,} unordered pairs, including self-products (limit 0.001). "
             f"It occurred in batch {worst['batch']} for `{worst['a']}` and `{worst['b']}`. Each difference is scaled "
             'by the product of the two archived vector norms. A zero product requires exact agreement. '
             f"[Tiny-model direct-gradient check]({link('tests/test_full_model_vectors.py')}) · [Compute receipt](compute.json)",
             '', *section(summary, extension), '',
             f"[Report and figure generator]({link('scripts/report_full_model.py')})", '']
    if extension:
        receipt = json.loads((dest / 'compute.json').read_bytes())
        models = receipt['gpus']
        assignments = receipt['plan']['batch_groups']
        if len(models) != len(assignments) or any(m not in {'NVIDIA A10', 'NVIDIA A10G'} for m in models):
            raise ValueError('Missing or unexpected extension hardware')
        workers = ', '.join(f'worker {i} used {model} for {len(batches)} batches'
                            for i, (model, batches) in enumerate(zip(models, assignments, strict=True)))
        lines[4:4] = [f'For this panel, {workers}. [GPU records and batch assignments](compute.json)', '']
        if panel == 'confirmation':
            lines[-2:-2] = [*refit_table(dest), '',
                            f"[Poster figure (PDF)]({link('results/poster/full-model-extension.pdf')}) · "
                            f"[300 dpi PNG]({link('results/poster/full-model-extension.png')})", '']
        else:
            lines[-2:-2] = [
                'For the exploratory confirmation table, each parameter set also has seven scales fitted '
                'on these discovery batches. [Discovery refit scales and source hash](refit-scales.json)', '']
        lines[-2:-2] = ['[Batch scatter and error of the average update](../split/README.md)', '']
    (dest / 'README.md').write_text('\n'.join(lines))


def research_log(panel, summary, extension):
    folder = panel_dir(panel, extension)
    receipt = json.loads((folder / 'compute.json').read_bytes())
    day = datetime.fromisoformat(receipt['worker_ended_utc']).astimezone(ZoneInfo('America/New_York')).date()
    log = ROOT / 'docs/research-log.md'
    relative = os.path.relpath(folder, log.parent)
    name = EXTENSION_LABEL if extension else 'eight registered batches'
    heading = f'## Full-model check, {panel}, {name}, {day}'
    ratios = [summary['sets'][s]['methods']['count']['raw_over_uncorrected'] for s in SETS]
    ref_cos = [summary['sets'][s]['reference_split_half_cosine'] for s in SETS]
    values = lambda seq: ', '.join(f'{v:.5g}' for v in seq)
    validation = summary['rms_validation']
    if 'gpus' in receipt:
        devices = receipt['gpus']
        if not devices or not set(devices) <= {'NVIDIA A10', 'NVIDIA A10G'}:
            raise ValueError('Unexpected GPU in extension receipt')
        groups = receipt['plan']['batch_groups']
        if len(groups) != len(devices) or sorted(b for group in groups for b in group) != list(range(64)):
            raise ValueError('Incomplete coverage of the extension batches')
        device_label = (f'{len(devices)} GPUs ({", ".join(devices)} in worker order, '
                        f'{", ".join(str(len(g)) for g in groups)} batches per device)')
        compute_text = (f'The replay used {device_label} for {receipt["worker_seconds"]:.0f} seconds, '
                        f'with an estimated compute cost of ${receipt["worker_usd"]:.2f}.')
    else:
        compute_text = (f'The {receipt["gpu"]} worker ran for {receipt["worker_seconds"]:.0f} seconds, '
                        f'with an estimated worker cost of ${receipt["worker_usd"]:.2f}.')
    storage = (f' The five-day upper bound for temporary exchange storage was ${receipt["storage_liability_usd"]:.2f}.'
               if receipt.get('storage_liability_usd') else '')
    text = (f'{heading}\n\nColumn 2 used {len(summary["batches"])} candidate batches and the mean of the same '
            'reference batches. In order of final RMSNorm, all parameters, attention and MLP, the ratios '
            f'of Count to Uncorrected raw batch error were {values(ratios)}. The reference split-half cosines '
            f'were {values(ref_cos)}. The largest norm-scaled replay difference was '
            f'{validation["max_scaled_error"]:.6g} across {validation["pairs_checked"]:,} archived pairs '
            f'(limit 0.001). {compute_text}{storage} '
            f'[Methods and tables]({relative}/README.md) · [Full precision]({relative}/summary.json) · '
            f'[Worker receipt]({relative}/compute.json)')
    if extension and panel == 'discovery':
        text += (' The extension accepted NVIDIA A10 and A10G cards under the same 0.001 replay limit. '
                 'The exploratory analysis fitted one scale per method on each parameter set using all 64 '
                 f'discovery batches. [Hardware check](../scripts/modal_full_model_batches.py) · '
                 f'[Discovery refit scales]({relative}/refit-scales.json)')
    elif extension:
        refit = json.loads((folder / 'refit-summary.json').read_bytes())
        gaps = refit['parameter_sets']['all']['contrasts']
        def gap(name):
            v = gaps[name]
            lo, hi = v['ci95']
            return f'{v["difference"]:+.6g} [{lo:+.6g}, {hi:+.6g}]'
        text += (f' With the exploratory full-model discovery scales, confirmation gave '
                 f'{gap("count_minus_assigned")} for Count minus assigned and '
                 f'{gap("shuffled_minus_assigned")} for shuffled minus assigned. '
                 f'[Paired estimates and intervals]({relative}/refit-summary.json)')
    existing = log.read_text()
    if heading in existing:
        if text not in existing:
            raise ValueError(f'{heading} already exists with different values')
    else:
        log.write_text(existing.rstrip() + '\n\n' + text + '\n')


def poster_numbers(panel, summary, extension):
    path = ROOT / 'results/poster/numbers.md'
    title = f"## Full-model check · {panel.capitalize()} · {EXTENSION_LABEL if extension else 'eight registered batches'}"
    text = path.read_text()
    source = os.path.relpath(panel_dir(panel, extension), path.parent)
    interval = (' Brackets give 95% candidate-batch bootstrap intervals with the reference held fixed.'
                if extension else '')
    extra = ['', *refit_table(path.parent)] if extension and panel == 'confirmation' else []
    amount = '\n'.join([title, '', f'Column 2, {len(summary["batches"])} batches per panel, scalars fitted on the final RMSNorm layer.'
                        f'{interval} [Per-batch statistics]({source}/summary.json) · '
                        f'[Method and subset definitions]({source}/README.md)', '', *section(summary, extension), *extra, ''])
    if title in text:
        if amount.rstrip() not in text:
            raise ValueError(f'{title} is already present with different values')
    else:
        path.write_text(text.rstrip() + '\n\n' + amount)


def figure(extension):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    panels = [read_panel('discovery', extension), read_panel('confirmation', extension)]
    from matplotlib.patches import Patch

    colors = ('#2b67a0', '#007568')
    fig, axes = plt.subplots(2, 2, figsize=(17, 11.2))
    fig.subplots_adjust(left=.148, right=.98, bottom=.10, top=.817, hspace=.51, wspace=.40)
    title_note = f"{len(panels[0]['batches'])} batches per panel"
    fig.text(.035, .95, 'Raw gradient batch error under induced drift', fontsize=27, weight='bold', color='#172a39')
    fig.text(.035, .912, EXTENSION_LABEL if extension else title_note, fontsize=14, color='#435964')
    fig.legend([Patch(color=c) for c in colors], ['Discovery', 'Confirmation'], frameon=False,
               loc='upper right', bbox_to_anchor=(.98,.973), ncols=2, prop={'size': 14})
    for ax, (key, label) in zip(axes.flat, SETS.items(), strict=True):
        for i, panel in enumerate(panels):
            metrics = panel['sets'][key]['methods']
            values = [metrics[m]['raw_batch_error'] for m in METHODS]
            positions = [j + (i-.5)*.34 for j in range(len(METHODS))]
            ax.barh(positions, values, height=.30, color=colors[i], zorder=3)
            if extension:
                intervals = [metrics[m]['ci95']['raw_batch_error'] for m in METHODS]
                ax.hlines(positions, [p[0] for p in intervals], [p[1] for p in intervals],
                          color='#172a39', lw=1.4, zorder=4)
        ax.set_yticks(range(len(METHODS)), list(METHODS.values()), fontsize=11)
        ax.set_ylim(len(METHODS)-.43, -.63)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-3,4))
        ax.xaxis.set_major_formatter(fmt)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#dbe3e6')
        ax.tick_params(axis='both', length=0, pad=5)
        for side in ('left', 'top', 'right'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#bbc8cb')
        ax.text(0, 1.17, label, transform=ax.transAxes, fontsize=18, weight='bold', color='#172a39')
        ax.set_title(title_note, loc='left', fontsize=11.7, pad=8, color='#435964')
    note = 'Bars show mean squared distance to the reference. Horizontal scales differ by parameter set.'
    if extension:
        note += ' Whiskers show 95% candidate-batch bootstrap intervals.'
    fig.text(.035, .035, note,
             fontsize=13, color='#435964')
    dest = ROOT / 'results/poster' / ('full-model-extension' if extension else 'full-model-check')
    fig.savefig(dest.with_suffix('.png'), dpi=300)
    fig.savefig(dest.with_suffix('.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=('discovery', 'confirmation'))
    parser.add_argument('--extension', action='store_true')
    args = parser.parse_args()
    record = read_panel(args.panel, args.extension)
    panel_readme(record, args.extension)
    poster_numbers(args.panel, record, args.extension)
    research_log(args.panel, record, args.extension)
    if args.panel == 'confirmation':
        figure(args.extension)
