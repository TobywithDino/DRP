"""Score a finished run again, without running the models.

run.py scores only right after inference. Use this after the scoring code changes
(e.g. the judge-output fix in vlmeval/dataset/utils/mathv.py).
The judge results are cached in <model>_<data>_<judge>.xlsx next to the predictions,
so the judge is not called again; only the score is computed again and saved to
<model>_<data>_<judge>_score.csv. If that cache is missing, the judge runs; then the
reasoner server from scripts/serve_drp.sh must be up.

Usage:
    python scripts/drp_score.py --model DRPPnB-VL7B-Q3-4B-Label --data MathVision_MINI
"""
import argparse
import os
import os.path as osp

# The same judge as scripts/run_drp_local.sh: Qwen3-4B on the reasoner server, in place of gpt-4o-mini.
os.environ.setdefault('LOCAL_LLM', 'Qwen3-4B')
os.environ.setdefault('OPENAI_API_KEY', 'sk-local')
os.environ.setdefault('OPENAI_API_BASE', 'http://127.0.0.1:8002/v1/chat/completions')

from vlmeval.dataset import build_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default='MathVision_MINI')
    ap.add_argument('--judge', default='gpt-4o-mini')
    ap.add_argument('--work-dir', default='outputs')
    ap.add_argument('--nproc', type=int, default=16)
    args = ap.parse_args()

    # run.py links outputs/<model>/<model>_<data>.xlsx to the latest run's prediction file
    link = osp.join(args.work_dir, args.model, f'{args.model}_{args.data}.xlsx')
    assert osp.exists(link), f'no prediction file: {link}'
    pred = osp.realpath(link)
    cache = pred.replace('.xlsx', f'_{args.judge}.xlsx')
    print(f'predictions: {pred}')
    print(f'judge cache: {cache}' if osp.exists(cache) else 'judge cache: missing, the judge will run')

    judge_kwargs = dict(model=args.judge, nproc=args.nproc, verbose=False, retry=3,
                        chat_template_kwargs={'enable_thinking': False})
    score = build_dataset(args.data).evaluate(pred, **judge_kwargs)
    print(score.to_string() if hasattr(score, 'to_string') else score)


if __name__ == '__main__':
    main()
