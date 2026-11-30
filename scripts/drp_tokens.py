"""Token and time report for DRPLocal runs.

Reads the per-sample JSON logs written by DRPLocal
(drp_logs/<model>/<dataset>/<index>.<ext>_<time>.json) and, if present, the judged
result file from run.py (outputs/<model>/.../<model>_<dataset>_*.xlsx with a per-sample
`hit` column, e.g. LogicVista, or `score` column, e.g. MathVerse). Prints mean tokens per stage, accuracy, and E3 = A^2 / T from
Plan-and-Budget (A in %, T = mean reasoner output tokens per question).

Usage:
    python scripts/drp_tokens.py --model DRPLocal-VL7B-Q3-4B-Greedy --data MathVerse_MINI_Vision_Only
"""
import argparse
import glob
import json
import os
import os.path as osp
from collections import defaultdict

import pandas as pd


def load_logs(log_dir):
    """Latest log per sample index."""
    latest = {}
    for f in glob.glob(osp.join(log_dir, '*.json')):
        name = osp.basename(f)[:-len('.json')]
        img, ts = name.rsplit('_', 2)[0], '_'.join(name.rsplit('_', 2)[1:])
        idx = osp.splitext(img)[0]
        if idx not in latest or ts > latest[idx][0]:
            latest[idx] = (ts, f)
    rows = []
    for idx, (_, f) in latest.items():
        with open(f) as fh:
            d = json.load(fh)
        u = d.get('usage')
        if not u:
            continue
        row = {'index': idx, 'wall_time': u['wall_time']}
        for role in ('observer', 'reasoner', 'planner'):
            for k, v in u.get(role, {}).items():
                row[f'{role}_{k}'] = v
        plan = next((p for p in d['process'] if p.get('step') == 'plan'), None)
        if plan:  # DRPPlanBudget logs
            row['level_used'] = plan['plan']['level']
            row['budget_total'] = plan['budget']['total']
        for c in u['calls']:
            st = c.get('stage', '?')
            row[f'{st}_out'] = row.get(f'{st}_out', 0) + c['completion_tokens']
            row[f'{st}_think'] = row.get(f'{st}_think', 0) + max(c['think_tokens'], 0)
            row[f'{st}_trunc'] = row.get(f'{st}_trunc', 0) + int(c['finish_reason'] == 'length')
            row[f'{st}_forced'] = row.get(f'{st}_forced', 0) + int(bool(c.get('forced')))
        rows.append(row)
    return pd.DataFrame(rows)


def find_eval(work_dir, model, data):
    cands = []
    for f in glob.glob(osp.join(work_dir, model, '**', f'{model}_{data}_*.xlsx'), recursive=True):
        try:
            df = pd.read_excel(f)
        except Exception:
            continue
        if {'res', 'answer', 'choices'} <= set(df.columns) and not {'hit', 'score'} & set(df.columns):
            # MathVision keeps only the extracted answer (`res`); right/wrong is computed
            # in MATH_V_acc, so compute it here the same way.
            from vlmeval.dataset.utils.mathv import post_check
            df['hit'] = [bool(post_check(r, prefetch=False)) for _, r in df.iterrows()]
        for col in ('hit', 'score'):
            if col in df.columns:
                cands.append((osp.getmtime(f), f, df.rename(columns={col: 'hit'})))
                break
    if not cands:
        return None, None
    _, f, df = max(cands, key=lambda x: x[0])
    return f, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--log-root', default='drp_logs')
    ap.add_argument('--work-dir', default='outputs')
    ap.add_argument('--csv', default=None, help='save the per-sample table here')
    ap.add_argument('--by-level', action='store_true', help='also break down by the dataset level column')
    args = ap.parse_args()

    df = load_logs(osp.join(args.log_root, args.model, args.data))
    if df.empty:
        print('no logs found')
        return
    f, ev = find_eval(args.work_dir, args.model, args.data)
    if ev is not None:
        ev = ev[['index', 'hit']].copy()
        ev['index'] = ev['index'].astype(str)
        ev['hit'] = ev['hit'].astype(float)
        df = df.merge(ev, on='index', how='left')

    n = len(df)
    print(f'{args.model} on {args.data}: {n} samples with logs')
    def stage_order(s):  # describe, plan, query_r1, observe_r1, query_r2, observe_r2, ..., final
        if s == 'describe':
            return (0, 0, 0)
        if s == 'plan':
            return (0, 0, 1)
        if s == 'final':
            return (2, 0, 0)
        return (1, int(s.rsplit('_r', 1)[1]), 0 if s.startswith('query') else 1)
    stages = sorted({c[:-4] for c in df.columns if c.endswith('_out')}, key=stage_order)
    print(f'\n{"stage":<14}{"out tok":>10}{"think tok":>11}{"truncated":>11}{"forced":>8}')
    for st in stages:
        out = df[f'{st}_out'].fillna(0).mean()
        think = df[f'{st}_think'].fillna(0).mean()
        tr = int(df[f'{st}_trunc'].fillna(0).sum())
        fo = int(df[f'{st}_forced'].fillna(0).sum())
        print(f'{st:<14}{out:>10.0f}{think:>11.0f}{tr:>11d}{fo:>8d}')
    # tokens written by Qwen3-4B per question: reasoner calls + planner call (planner is 0 for the baseline)
    df['llm_out'] = df['reasoner_completion_tokens'] + df.get('planner_completion_tokens', 0)
    t_lm = df['llm_out'].mean()
    t_vl = df['observer_completion_tokens'].mean()
    print(f'\nmean per question: reasoner out {df["reasoner_completion_tokens"].mean():.0f} '
          f'(think {df["reasoner_think_tokens"].mean():.0f}), planner out '
          f'{df.get("planner_completion_tokens", pd.Series([0])).mean():.0f}, LLM total out {t_lm:.0f}; '
          f'observer out {t_vl:.0f}, reasoner in {df["reasoner_prompt_tokens"].mean():.0f}')
    print(f'mean wall time per question: {df["wall_time"].mean():.1f} s '
          f'(reasoner {df["reasoner_latency"].mean():.1f} s, observer {df["observer_latency"].mean():.1f} s)')
    if 'hit' in df.columns and df['hit'].notna().any():
        acc = 100 * df['hit'].fillna(0).mean()
        print(f'accuracy {acc:.2f}%  (judge file: {f})')
        print(f'E3 = A^2/T = {acc ** 2 / t_lm:.3f}  (T = LLM total out tokens = reasoner + planner)')
    if args.by_level:
        from vlmeval.dataset import build_dataset
        data = build_dataset(args.data).data
        if 'level' in data.columns:
            lv = dict(zip(data['index'].astype(str), data['level']))
            df['level'] = df['index'].map(lv)
            cols = {'n': ('index', 'size'), 'llm_out': ('llm_out', 'mean'), 'wall_s': ('wall_time', 'mean')}
            if 'budget_total' in df:
                cols['budget'] = ('budget_total', 'mean')
            if 'hit' in df:
                cols['acc%'] = ('hit', lambda x: 100 * x.fillna(0).mean())
            print('\nby dataset level:')
            print(df.groupby('level').agg(**cols).round(1).to_string())
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f'saved {args.csv}')


if __name__ == '__main__':
    main()
