#!/usr/bin/env python3
"""Export a reviewable comparison from saved task outcomes, without running models.

Only an explicit allowlist is read. No prompts, completions, checkpoints or unrelated
research are exported. Historical summaries are compared, never silently overwritten.
"""
import csv
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/public_evaluations_2026-10-28'
MODELS = {
    'afm3': 'Apple AFM (system default; variant unverified)',
    'ternary_bonsai_4b': 'Ternary Bonsai 4B (2-bit MLX)',
    'granite_mlx': 'IBM Granite 4.2 3B (saved run label)',
    'lfm8b': 'LiquidAI LFM 2.5 8B A1B (saved run label)',
    'gemma4_e4b': 'Google Gemma 4 E4B (4-bit MLX)',
}
SUITES = {
    'humaneval': ('HumanEval', 164),
    'tooluse': ('Telos tool-use', 30),
    'cyber': ('Telos cybersecurity', 50),
    'gpqa_diamond': ('GPQA Diamond', 198),
    'mmlu_science': ('MMLU Science selection', 833),
    'competition_math': ('Competition MATH selection', 700),
    'arc': ('ARC-Challenge', 1172),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, provenance, discrepancies, task_rows = [], [], [], []
    expected_ids = {}
    for model, name in MODELS.items():
        summary_path = ROOT / f'logs/eval_report_{model}_master_summary.json'
        summary = json.loads(summary_path.read_text())
        provenance.append({'path': str(summary_path.relative_to(ROOT)), 'sha256': sha(summary_path)})
        for suite, (label, expected_n) in SUITES.items():
            source = Path(summary[suite]['report_file'])
            source = source if source.is_absolute() else ROOT / source
            source = source.resolve()
            source.relative_to(ROOT / 'logs')  # reject unexpected destinations
            report = json.loads(source.read_text())
            block = report[report['benchmark_type']]
            block = block.get('functional', block)
            tasks = block['tasks']
            ids = [t['id'] for t in tasks]
            assert len(tasks) == block['total_tasks'] == expected_n, (model, suite, 'count')
            assert len(set(ids)) == len(ids), (model, suite, 'duplicate IDs')
            expected_ids.setdefault(suite, set(ids))
            assert set(ids) == expected_ids[suite], (model, suite, 'different task IDs')
            passed = sum(t.get('outcome') == 'PASSED' if 'outcome' in t else t['passed'] is True for t in tasks)
            pct = round(passed / len(tasks) * 100, 2)
            reported = block.get('pass_at_1_pct', block.get('pass_rate_pct'))
            assert pct == round(reported, 2), (model, suite, 'report/rows disagreement')
            flags = Counter()
            for t in tasks:
                for key, value in t.get('extended_metrics', {}).items():
                    if ('recover' in key or 'repair' in key) and value:
                        flags[key] += 1
                task_rows.append({'model': model, 'suite': suite, 'id': t['id'],
                                  'outcome': t.get('outcome', 'PASSED' if t.get('passed') else 'FAILED')})
            row = {'model': model, 'name': name, 'suite': suite, 'label': label,
                   'passed': passed, 'total': len(tasks), 'saved_success_pct': pct,
                   'retry_flags': dict(flags), 'report': str(source.relative_to(ROOT)),
                   'sha256': sha(source), 'timestamp': report.get('timestamp')}
            rows.append(row)
            for field, actual in [('pass_at_1_pct', pct), ('total_tasks', len(tasks)),
                                  ('ast_validity_pct', block.get('ast_validity_pct', block.get('syntax_validity_pct')))]:
                old = summary[suite].get(field)
                if old is not None and actual is not None and old != actual:
                    discrepancies.append({'model': model, 'suite': suite, 'field': field,
                                          'summary': old, 'detailed_report': actual})
            outcomes = block.get('execution_outcomes')
            if outcomes is not None and summary[suite].get('execution_outcomes') != outcomes:
                discrepancies.append({'model': model, 'suite': suite, 'field': 'execution_outcomes',
                                      'summary': summary[suite].get('execution_outcomes'), 'detailed_report': outcomes})

    data = {'prepared': '2026-10-28', 'status': 'review draft; archived outcomes, not a controlled pass@1 leaderboard',
            'tasks_per_model': sum(n for _, n in SUITES.values()), 'rows': rows,
            'summary_sources': provenance, 'summary_discrepancies': discrepancies}
    (OUT / 'results.json').write_text(json.dumps(data, indent=2) + '\n')
    for filename, records in [('results.csv', rows), ('task_outcomes.csv', task_rows)]:
        with (OUT / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    table = '| Suite | Tasks | AFM default | Bonsai | Granite | LFM | Gemma |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for suite, (label, n) in SUITES.items():
        cells = [next(r for r in rows if r['model'] == m and r['suite'] == suite) for m in MODELS]
        table += f'| {label} | {n:,} | ' + ' | '.join(f"{r['saved_success_pct']:.2f}% ({r['passed']}/{r['total']})" for r in cells) + ' |\n'
    notes = '''# Five local model evaluations: what the saved results show

Ivan Samuel · Wing It Research · Review draft prepared 28 October 2026

We evaluated Apple’s on-device Foundation Models interface, Ternary Bonsai 4B,
IBM Granite, LiquidAI LFM, and Google Gemma using the Telos harness. The retained
reports cover the same 3,147 task IDs per model across seven suites. The table
below is regenerated from individual recorded outcomes, rather than the older
master summaries. This verifies archive consistency; it does not independently
validate every answer, scorer, or original model configuration.

**These are saved success rates, not a controlled pass@1 leaderboard.** Some
reports combine original responses with successful selective retries, and the
models used different generation budgets, prompts, and answer extraction.

'''
    notes += table
    notes += '''
Gemma has the highest recorded success rate in four suites: HumanEval, tool-use,
cybersecurity, and GPQA. LFM leads the recorded MMLU selection; Granite leads
the recorded MATH selection and ARC. These are descriptive comparisons of the
retained reports, not evidence of model superiority under matched conditions.

## What was measured

- HumanEval: recorded Python execution outcomes, not merely AST validity.
- Tool-use: Telos’s 30-task local tool-name and argument-matching suite. This is
  **not an official Berkeley Function Calling Leaderboard result**. The stored
  configuration references a different 100-task JSON file, but the evaluator
  uses the 30-task Python suite; the exported denominator is the actual 30 rows.
- Cybersecurity: a 50-task local CWE/remediation rubric using identifier and
  required/forbidden code-pattern checks. This is not a proof of exploit resistance
  or comprehensive security correctness. No causal refusal explanation is claimed.
- Science/math: the retained GPQA, MMLU, MATH and ARC task selections, scored by
  the local answer extraction and comparison logic. MMLU and MATH selections
  should not be presented as their entire parent benchmarks.

## Model identity and execution

- Apple: the historical bridge used `SystemLanguageModel.default`. The label
  `afm-3-core-advanced` was a harness identifier, not a verified model selector.
  Publish this as Apple AFM, system-default model, variant unverified. Current
  hardware or current SDK capabilities cannot establish the historical variant.
- Bonsai: saved loaded-model metadata identifies
  `prism-ml/Ternary-Bonsai-4B-mlx-2bit`, 2-bit, via LM Studio. The configuration’s
  generic “4-bit MLX” text is contradicted by that metadata.
- Gemma: saved loaded-model metadata identifies `google/gemma-4-e4b`, 4-bit,
  via LM Studio. The reported file size is not measured runtime memory.
- Granite and LFM: retained run labels identify Granite 4.2 3B MLX and
  LFM 2.5 8B A1B MLX through LM Studio. Exact checkpoint revisions and loaded
  quantization are not established by the summaries alone.
- Phi-4 Mini has only three suites in its master summary and is excluded from
  this seven-suite comparison.

## Retry and budget limits

The reports explicitly flag successful recoveries at 4,096 tokens: AFM has 28
GPQA and 49 MATH rows; Granite has 35 GPQA and 204 MATH rows. Granite also has
16 MMLU and 572 ARC rows marked `repaired_16000_tokens`. That marker’s name is
not reliable evidence of its token budget: the current repair script requests
4,096 tokens. These counts are markers in the saved outcomes, not complete
counts of attempts. Failed retry attempts may not be fully represented.

Gemma and Bonsai configurations specify 1,024 tokens for ARC, 2,048 for MMLU,
HumanEval and tool-use, 8,192 for GPQA and MATH, and 4,096 for cybersecurity.
Reasoning/final-answer handling also differs between adapters. A clean matched
comparison requires fresh immutable first-attempt records under a common policy.
No new inference was run to prepare this publication draft.

## Corrections and reproducibility

Bonsai’s master summary disagrees with five detailed success rates: HumanEval
73.78 → 71.95; GPQA 32.32 → 26.77; MMLU 63.75 → 62.55; MATH 58.14 → 56.71;
ARC 55.38 → 54.61. The older social graphic must not be reused. Gemma’s summary
also simplifies HumanEval failure categories and claims 100% AST validity,
whereas the detailed report contains syntax failures. Detailed reports govern
this draft; historical files have been preserved.

`results.json` records report paths, SHA-256 hashes, original timestamps,
retry markers and all detected summary discrepancies. `results.csv` contains
suite scores. `task_outcomes.csv` contains task IDs and outcomes without prompts
or model completions. The exporter verifies report denominators, unique IDs,
identical task-ID sets across all five models, and task-derived scores.

From the Telos repository, regenerate with:

```sh
python3 scripts/prepare_public_evaluation_archive.py
```

These results do not establish equal-compute performance, memory efficiency,
statistical superiority, or a “first external evaluation” claim. Source datasets
and scorer versions need a historical provenance review before describing this
as a fully reproducible benchmark release. Raw dataset questions and responses
are deliberately not included in this publication bundle.
'''
    (OUT / 'REPORT.md').write_text(notes)
    audit = ['# Publication audit', '', f'{len(rows)} suite reports verified against {len(task_rows):,} task outcomes.',
             'All five models contain identical task-ID sets within each suite.', '',
             '## Master-summary discrepancies', '', '```json', json.dumps(discrepancies, indent=2), '```', '',
             '## Release status', '',
             'Ready for editorial review as a qualified archive comparison. Not ready for an unqualified pass@1 leaderboard.',
             'No original logs or existing site files were changed. No models were run and nothing was deployed.']
    (OUT / 'AUDIT.md').write_text('\n'.join(audit) + '\n')
    (OUT / 'LAUNCH_DRAFTS.md').write_text('''# Launch drafts — review before posting

## LinkedIn

We compared saved local evaluation results for Apple AFM, Ternary Bonsai 4B,
IBM Granite, LiquidAI LFM, and Google Gemma across 3,147 tasks in seven suites.

The most useful part of preparing the release was auditing the measurements:
we found stale summary scores, unverified Apple model-variant attribution,
and selective retries that make an ordinary pass@1 leaderboard misleading.

Our report publishes the recorded outcomes with those qualifications,
task-level counts, source hashes, and the local scoring rules. Different
budgets and retry policies mean this is an archive comparison, not an
equal-compute ranking.

[Insert the reviewed public report URL before posting.]

## X

Preparing our AFM / Bonsai / Granite / LFM / Gemma results: 3,147 tasks across
7 suites. The audit found stale summaries and selective retries, so we’re
sharing qualified outcomes—not a clean pass@1 ranking. Counts + provenance included.

## Hacker News

Suggested title: Auditing five local model evaluations: results and measurement pitfalls

Submit the reviewed public report URL. In a discussion comment, disclose
authorship and explain the variant uncertainty, differing budgets and retries.
Do not use “first external”, “official BFCL”, or “best overall” in the title.
''')
    html_rows = ''.join('<tr><th scope="row">' + html.escape(label) + f'</th><td>{n:,}</td>' +
                        ''.join(f'<td>{next(r for r in rows if r["model"] == m and r["suite"] == s)["saved_success_pct"]:.2f}%</td>' for m in MODELS) + '</tr>'
                        for s, (label, n) in SUITES.items())
    (OUT / 'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Five local model evaluations · Review draft</title>
<style>body{margin:0;background:#faf6ee;color:#29251f;font:18px/1.6 Georgia,serif}main{max-width:1100px;margin:auto;padding:48px 24px}h1{font-size:clamp(30px,5vw,58px);line-height:1.1}small{font:13px system-ui;letter-spacing:.08em}aside{border-left:4px solid #a64b32;padding:12px 20px;background:#f1e7d9}table{border-collapse:collapse;width:100%;font:14px/1.5 system-ui}th,td{padding:14px;text-align:right;border-bottom:1px solid #d8cdbd}th:first-child{text-align:left}a{color:#85432d}.scroll{overflow:auto}nav{display:flex;gap:24px;flex-wrap:wrap}</style>
<main><small>WING IT RESEARCH · 28 OCTOBER 2026 · REVIEW DRAFT</small>
<h1>Five local model evaluations.<br>What the saved results show.</h1>
<p>Apple AFM, Bonsai, Granite, LFM and Gemma. Seven suites, 3,147 recorded tasks per model.</p>
<aside><strong>Saved success rates, not a controlled pass@1 leaderboard.</strong> AFM and Granite include selective retries. Generation budgets differ. Apple’s historical Core/Core Advanced variant is unverified.</aside>
<div class="scroll"><table><caption>Percent of recorded task outcomes marked passed</caption><thead><tr><th>Suite</th><th>Tasks</th><th>AFM default</th><th>Bonsai</th><th>Granite</th><th>LFM</th><th>Gemma</th></tr></thead><tbody>''' + html_rows + '''</tbody></table></div>
<p>Tool-use and cybersecurity are local Telos rubrics. The tool-use scores are not official BFCL results. All cells were checked against individual saved outcomes; no new inference was run.</p>
<nav><a href="REPORT.md">Full report and limitations</a><a href="results.csv">Suite data</a><a href="results.json">Provenance and audit</a><a href="task_outcomes.csv">Task outcomes</a></nav></main></html>''')
    print(f'Prepared {OUT}: {len(rows)} reports, {len(task_rows):,} outcomes; {len(discrepancies)} summary discrepancies.')


if __name__ == '__main__':
    main()
