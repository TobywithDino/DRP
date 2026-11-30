"""Make the budget table for DRPPlanBudget from a finished baseline run.

For each difficulty level it stores the baseline's mean reasoner output tokens per
question (all reasoner calls added up). DRPPlanBudget then uses
budget = budget_ratio * table[level].

Usage:
    python scripts/drp_budget_table.py --model DRPLocal-VL7B-Q3-4B-Sample --data MathVision_MINI
    -> configs/drp_budget/MathVision_MINI.json
"""
import argparse
import glob
import json
import os
import os.path as osp

import pandas as pd

from vlmeval.dataset import build_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='DRPLocal-VL7B-Q3-4B-Sample')
    ap.add_argument('--data', default='MathVision_MINI')
    ap.add_argument('--log-root', default='drp_logs')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    data = build_dataset(args.data).data
    assert 'level' in data.columns, f'{args.data} has no level column'
    level = dict(zip(data['index'].astype(str), data['level'].astype(int)))

    latest = {}
    for f in glob.glob(osp.join(args.log_root, args.model, args.data, '*.json')):
        idx = osp.basename(f).split('.')[0]
        if idx not in latest or f > latest[idx]:
            latest[idx] = f
    rows = []
    for idx, f in latest.items():
        with open(f) as fh:
            u = json.load(fh)['usage']
        rows.append({'index': idx, 'level': level[idx], 'tokens': u['reasoner']['completion_tokens']})
    df = pd.DataFrame(rows)
    print(f'{len(df)} of {len(data)} questions have baseline logs')
    if len(df) < len(data):
        print('WARNING: the baseline run is not finished, the table is only provisional')

    g = df.groupby('level')['tokens']
    table = {
        'source': f'{args.model} on {args.data}',
        'n_questions': int(len(df)),
        # an unfinished baseline gives a provisional table; DRPPlanBudget refuses it unless
        # DRP_ALLOW_PROVISIONAL=1 is set (only for smoke tests)
        'provisional': bool(len(df) < len(data)),
        'overall': round(float(df['tokens'].mean()), 1),
        'per_level': {str(k): round(float(v), 1) for k, v in g.mean().items()},
        'n_per_level': {str(k): int(v) for k, v in g.size().items()},
    }
    out = args.out or f'configs/drp_budget/{args.data}.json'
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(table, f, indent=2)
    print(json.dumps(table, indent=2))
    print(f'saved {out}')


if __name__ == '__main__':
    main()
