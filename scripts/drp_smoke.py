"""Run a DRP model on the first few samples of a dataset and print tokens per stage.

Needs the servers from scripts/serve_drp.sh. Example:
    python scripts/drp_smoke.py --model DRPLocal-VL7B-Q3-4B-Greedy --data MathVerse_MINI_Vision_Only --n 3
"""
import argparse
import json

from vlmeval.config import supported_VLM
from vlmeval.dataset import build_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='DRPLocal-VL7B-Q3-4B-Greedy')
    ap.add_argument('--data', default='MathVerse_MINI_Vision_Only')
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--start', type=int, default=0)
    args = ap.parse_args()

    model = supported_VLM[args.model]()
    model.base_log_dir = model.base_log_dir + '_smoke'
    dataset = build_dataset(args.data)
    model.set_dump_image(dataset.dump_image)
    for i in range(args.start, args.start + args.n):
        line = dataset.data.iloc[i]
        msgs = model.build_prompt(line, dataset=args.data)
        status, pred, _ = model.generate_inner(msgs, dataset=args.data)
        # generate_inner already wrote the log; read the usage back from the newest file
        import glob, os
        logs = sorted(glob.glob(os.path.join(model.log_dir, '*.json')), key=os.path.getmtime)
        usage = json.load(open(logs[-1]))['usage']
        print('=' * 80)
        print(f'index {line["index"]} | answer: {line["answer"]}')
        print('prediction:', pred[-400:])
        for c in usage['calls']:
            print(f'  {c["stage"]:<12} in {c["prompt_tokens"]:>6} out {c["completion_tokens"]:>6} '
                  f'think {c["think_tokens"]:>6} {c["finish_reason"]:<7} {c["latency"]:>6.1f}s')
        print(f'  wall {usage["wall_time"]:.1f}s')


if __name__ == '__main__':
    main()
