"""DRP + Plan-and-Budget (P&B) on the reasoner.

Flow for one question (round = 2, same number of rounds as DRP):

    [planner(question) || observer(describe image)]          <- run at the same time
    -> reasoner query_r1 (plan + budget) -> observer answers 3 questions
    -> reasoner query_r2 (plan + budget) -> observer answers 3 questions
    -> reasoner final    (plan + per-sub-question budgets, P&B style)

* Planner: Qwen3-4B with thinking off, on the reasoner server. One call returns the
  sub-questions, hints, credits (sum 100) and, if no label is given, a level (1-5).
  This merges the two offline planner calls of P-and-B (break down + assess) into one.
* Budget: total reasoner budget B = budget_ratio * (baseline mean reasoner tokens at
  this level), read from a table made by scripts/drp_budget_table.py. Each query round
  gets query_share * B, the final call gets the rest. The final budget is split over the
  sub-questions with P&B's allocate_tokens (credit x decay schedule).
* The prompt tells the model the budget minus a margin. With hard_cap=True, thinking is
  also stopped at the budget and the model is made to answer right away (Qwen3's own
  thinking-budget trick); P&B itself only uses the prompt.

The observer prompts and the DRP prompts are copied unchanged from
QwenVLMultiStepAPI.generate_inner; only the plan and budget lines are added.
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import json_repair
import numpy as np
import pandas as pd
import requests

from vlmeval.api.drp_local import DRPLocal, LocalChatClient

# ---------------- DRP prompts (unchanged from QwenVLMultiStepAPI) ----------------
DESCRIBE_PROMPT = (
    "Please provide a detailed description of the image directly. If there are multiple images, "
    "please explain the differences and the related aspects between them. Do not provide or infer "
    "information that is not present in the images."
)

FOLLOW_UP_PROMPT = (
    "You are a professional visual analysis assistant. Please provide your analysis in JSON format with two parts:\n\n"
    "1. reasoning: Detailed analysis considering:\n"
    "   - Main visual elements in the image(s)\n"
    "   - Spatial relationships between these elements\n"
    "   - Any details that might help answer the question\n"
    "   - If multiple images, describe each and their relationships\n"
    "2. answer: Direct response to the question\n\n"
    "Question: {sub_question}\n\n"
    "Please return your response in this format:\n"
    "```json\n"
    "{{\n"
    '    "reasoning": "detailed analysis process",\n'
    '    "answer": "your answer",\n'
    "}}\n"
    "```"
)


def query_prompt(text, desc, history, plan_block, told):
    return (
        f"Question: {text}\n\n"
        f"Image Descriptions: {desc}\n"
        f"{history}\n"
        f"{plan_block}\n"                                                          # P&B: added
        "Please question whether the parts of the above image descriptions that are most relevant to the problem are correct and whether more visual information needs to be added. Based on the above problem and image descriptions, pose 3 questions that require further image analysis by a VLM.\n"
        f"Please only think a little, and use at most {told} tokens.\n\n"          # P&B: added
        "Please return the questions in the following JSON format:\n"
        "```json\n"
        "{\n"
        '    "question1": "first question",\n'
        '    "question2": "second question",\n'
        '    "question3": "third question"\n'
        "}\n"
        "```"
    )


def final_prompt(text, desc, history, level, steps_block, told):
    return (
        "Please answer the question through clear reasoning steps based on all the following visual information.\n\n"
        "Reasoning Steps:\n"
        "1. Information Integration:\n"
        "   - Organize all visual observations\n"
        "   - Identify key information points\n"
        "   - Establish connections between information\n\n"
        "2. Logical Reasoning:\n"
        "   - Conduct reasoning based on integrated information\n"
        "   - Explain the reasoning process\n"
        "   - Demonstrate conclusion reliability\n\n"
        f"Question: {text}\n\n"
        f"Image Descriptions: {desc}\n"
        f"{history}\n"
        # ---- P&B: added (wording from P-and-B _5_planned_local_weighted_model.py) ----
        f"Level: {level} out of 5\n\n"
        "You may think following these sub-questions or feel free to use other methods that works the best "
        "towards getting the final answer:\n"
        f"{steps_block}\n\n"
        f"Please solve the question efficiently and clearly, and use at most {told} tokens in total."
    )


# ---------------- planner prompt (P&B break_down + assess, merged into one call) ----------------
PLANNER_SYSTEM = (
    "You are an experienced expert in math and exam question designer. Your role is to help students break down "
    "challenging math problems into a series of simpler, high-level sub-questions.\n"
    "We don't want too many detailed sub-questions, which are not beneficial for testing students' ability in an exam. "
    "Each sub-question should build on the previous one so that, once all have been answered, the complete solution is clear.\n"
    "The problem comes with a figure that you cannot see. A separate vision model will describe the figure to the student, "
    "so a sub-question may ask the student to read information from the figure.\n\n"
    "Instructions:\n"
    "1. Generate 2 to 5 sub-questions that lead the student step by step to the complete solution. Use fewer sub-questions "
    "for easy problems and more for hard problems. {level_rule}\n"
    "2. Give each sub-question a brief hint that explains what the student will achieve by answering it.\n"
    "3. Assuming the whole problem is worth 100 points, give each sub-question a credit (an integer from 1 to 100). "
    "The credits MUST sum to 100.\n"
    "DO NOT solve the problem and DO NOT perform reasoning. Output the sub-questions directly based on your gut feelings.\n\n"
    "Return only JSON in this format:\n"
    '{{"level": <integer 1-5>, "subquestions": [{{"question": "...", "hint": "...", "credit": <integer>}}, ...]}}'
)
LEVEL_GIVEN = "The difficulty level of the problem is {level} out of 5, where 1 is easy and 5 is hard. Put this number in \"level\"."
LEVEL_PREDICT = ("First judge the difficulty level of the problem from 1 (easy) to 5 (hard), based on the conceptual depth, "
                 "the steps involved and the knowledge required, and put it in \"level\".")
PLANNER_USER = "A student has presented you with the following math problem:\nProblem: {problem}\n{level_line}Output:"

# Qwen3's official way to end thinking when the budget is used up.
EARLY_STOP = ("\n\nConsidering the limited time by the user, I have to give the solution based on the "
              "thinking directly now.\n</think>\n\n")


# ---------------- P&B budget schedules (copied from P-and-B) ----------------
def constant_schedule(i, N):
    return 1.0


def linear_decay(i, N):
    return N - i


def polynomial_decay(i, N, power=2):
    return (N - i) ** power


def exponential_decay(i, N, base=0.9):
    return base ** i


def cosine_anneal(i, N):
    return 0.5 * (1 + np.cos(np.pi * i / (N - 1))) + 0.1 if N > 1 else 1


SCHEDULES = {'constant': constant_schedule, 'linear': linear_decay, 'polynomial': polynomial_decay,
             'exponential': exponential_decay, 'cosine': cosine_anneal}


def allocate_tokens(credits, total_tokens, schedule_fn):
    """P&B: budget of step i ~ credit_i * schedule(i, N), floored; leftover goes to the largest."""
    N = len(credits)
    sched = np.array([schedule_fn(i, N) for i in range(N)], dtype=float)
    combined = np.array(credits, dtype=float) * sched
    combined /= combined.sum()
    tokens = np.floor(combined * total_tokens).astype(int)
    diff = int(total_tokens - tokens.sum())
    for i in np.argsort(-combined)[:diff]:
        tokens[i] += 1
    return [int(t) for t in tokens]


class DRPPlanBudget(DRPLocal):
    """DRP whose reasoner follows a plan and a token budget (Plan-and-Budget)."""

    def __init__(self,
                 use_label_level: bool = True,
                 budget_ratio: float = 0.5,
                 margin: float = 0.15,
                 query_share: float = 0.2,
                 decay: str = 'polynomial',
                 hard_cap: bool = True,
                 query_reserve: int = 256,
                 final_reserve: int = 512,
                 budget_table: str = 'configs/drp_budget/{dataset}.json',
                 planner_max_tokens: int = 1024,
                 planner_sampling: dict | None = None,
                 lm_tokenizer: str = 'models/Qwen3-4B',
                 **kwargs):
        super().__init__(**kwargs)
        assert decay in SCHEDULES, decay
        self.use_label_level = use_label_level
        self.budget_ratio = budget_ratio
        self.margin = margin
        self.query_share = query_share
        self.decay = decay
        self.hard_cap = hard_cap
        self.query_reserve = query_reserve
        self.final_reserve = final_reserve
        self.budget_table_tmpl = budget_table
        self._tables = {}
        # Qwen3 recommends T=0.7, top_p=0.8, top_k=20 for non-thinking mode.
        ps = dict(temperature=0.7, top_p=0.8, top_k=20)
        ps.update(planner_sampling or {})
        self.planner = LocalChatClient('planner', self.lm_api.model, self.lm_api.base_url,
                                       max_tokens=planner_max_tokens, enable_thinking=False,
                                       recorder=self._record, on_fail=self._fail, verbose=self.verbose, **ps)
        self._level_by_image = {}
        self._tok = None
        self._tok_path = lm_tokenizer
        self._tok_lock = threading.Lock()

    # ---------- dataset level labels: remembered when the prompt is built ----------
    def build_prompt(self, line, dataset):
        msgs = super().build_prompt(line, dataset)
        if 'level' in line and not pd.isna(line['level']):
            for m in msgs:
                if m['type'] == 'image':
                    self._level_by_image[m['value']] = int(line['level'])
        return msgs

    # ---------- per-question context shared with helper threads ----------
    def _fail(self):
        box = getattr(self._tls, 'fail_box', None)
        if box is not None:
            box[0] += 1

    def _in_ctx(self, fn):
        recs, box, t0 = self._tls.records, self._tls.fail_box, self._tls.t0

        def run(*args):
            self._tls.records, self._tls.fail_box, self._tls.t0 = recs, box, t0
            try:
                return fn(*args)
            finally:
                self._tls.records = None
        return run

    def _retry(self, fn, *args):
        for _ in range(self.retry):
            out = fn(*args)
            if out[0] == 0:
                return out
            time.sleep(1)
        return out

    # ---------- budget ----------
    def _budget_table(self, dataset):
        if dataset not in self._tables:
            path = self.budget_table_tmpl.format(dataset=dataset)
            assert os.path.exists(path), (f'Budget table {path} not found. Make it from the baseline run with '
                                          f'scripts/drp_budget_table.py first.')
            with open(path) as f:
                table = json.load(f)
            assert not table.get('provisional') or os.environ.get('DRP_ALLOW_PROVISIONAL') == '1', (
                f'{path} was made from an unfinished baseline. Remake it with scripts/drp_budget_table.py '
                f'after the baseline finishes (or set DRP_ALLOW_PROVISIONAL=1 for a smoke test).')
            self._tables[dataset] = table
        return self._tables[dataset]

    def _budgets(self, dataset, level):
        table = self._budget_table(dataset)
        base = table['per_level'].get(str(level), table['overall'])
        total = int(self.budget_ratio * base)
        cap_q = int(total * self.query_share)
        cap_f = total - self.round * cap_q
        told = lambda cap: int(cap * (1 - self.margin))  # noqa: E731
        return dict(base=base, total=total, cap_query=cap_q, cap_final=cap_f,
                    told_query=told(cap_q), told_final=told(cap_f))

    # ---------- planner ----------
    def _plan(self, text, level_label):
        if level_label is not None:
            level_rule, level_line = LEVEL_GIVEN.format(level=level_label), f'Level: {level_label} out of 5\n'
        else:
            level_rule, level_line = LEVEL_PREDICT, ''
        msgs = [{'role': 'system', 'content': PLANNER_SYSTEM.format(level_rule=level_rule)},
                {'role': 'user', 'content': PLANNER_USER.format(problem=text, level_line=level_line)}]
        status, content, rec = self._retry(
            lambda: self.planner.chat(msgs, extra={'response_format': {'type': 'json_object'}}))
        if rec is not None:
            rec['stage'] = 'plan'
        plan = {'raw': content, 'level': level_label, 'subquestions': []}
        try:
            d = json_repair.loads(content) if content else {}
        except Exception:
            d = {}
        if isinstance(d, dict):
            for s in (d.get('subquestions') or [])[:6]:
                if isinstance(s, dict) and str(s.get('question', '')).strip():
                    try:
                        credit = max(float(s.get('credit', 0)), 0.0)
                    except (TypeError, ValueError):
                        credit = 0.0
                    plan['subquestions'].append({'question': str(s['question']).strip(),
                                                 'hint': str(s.get('hint', '')).strip(), 'credit': credit})
            if level_label is None:
                try:
                    plan['level'] = min(max(int(d.get('level')), 1), 5)
                except (TypeError, ValueError):
                    plan['level'] = None
        if not plan['subquestions']:  # same fallback as P&B
            plan['subquestions'] = [{'question': 'Directly solve the problem.', 'hint': 'None.', 'credit': 100.0}]
            plan['fallback'] = True
        if plan['level'] is None:
            plan['level'] = 3
            plan['level_fallback'] = True
        tot = sum(s['credit'] for s in plan['subquestions'])
        for s in plan['subquestions']:  # normalized weights w_j (P&B: credits / 100)
            s['weight'] = s['credit'] / tot if tot > 0 else 1.0 / len(plan['subquestions'])
        return plan

    @staticmethod
    def _plan_block(plan):
        lines = [f"{i}. {s['question']} Hint: {s['hint']}" for i, s in enumerate(plan['subquestions'], 1)]
        return ('Solution plan from a planner (it did not see the image, so it may be incomplete):\n'
                + '\n'.join(lines) + '\n')

    # ---------- observer ----------
    def _observe(self, prompt, image_path, stage):
        vl_inputs = [{'type': 'text', 'value': prompt}] + [{'type': 'image', 'value': p} for p in image_path]
        status, content, rec = self._retry(self.vl_api.generate_inner, vl_inputs)
        if rec is not None:
            rec['stage'] = stage
        return content

    # ---------- budgeted reasoner call ----------
    def _tokenizer(self):
        with self._tok_lock:
            if self._tok is None:
                from transformers import AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(self._tok_path)
        return self._tok

    def _complete(self, prompt, max_tokens):
        payload = dict(model=self.lm_api.model, prompt=prompt, max_tokens=max_tokens, **self.lm_api.sampling)
        r = requests.post(f'{self.lm_api.base_url}/v1/completions', json=payload, timeout=self.lm_api.timeout)
        r.raise_for_status()
        resp = r.json()
        return resp['choices'][0]['text'], resp['choices'][0].get('finish_reason'), resp.get('usage', {}) or {}

    def _reason_once(self, prompt, cap, reserve, stage, budget_info):
        if not self.hard_cap:  # P&B as in the paper: the budget is only in the prompt
            status, content, rec = self.lm_api.chat([{'role': 'user', 'content': prompt}])
            if rec is not None:
                rec.update(stage=stage, forced=False, **budget_info)
            return status, content, rec
        raw = self._tokenizer().apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=True)
        t0 = time.time()
        try:
            text, finish, usage = self._complete(raw, cap)
            n_in, n_out, forced = usage.get('prompt_tokens', 0), usage.get('completion_tokens', 0), False
            if finish == 'length':
                # Budget used up: close the thinking (Qwen3 early stop) or let the cut answer finish.
                forced = '</think>' not in text
                cont = text + (EARLY_STOP if forced else '')
                text2, finish, usage2 = self._complete(raw + cont, reserve)  # its prompt repeats step 1, not counted
                text, n_out = cont + text2, n_out + usage2.get('completion_tokens', 0)
        except Exception as err:
            if self.verbose:
                print(f'[reasoner] request failed: {err}')
            self._fail()
            return -1, '', None
        if '</think>' in text:
            thinking, answer = text.split('</think>', 1)
        else:
            thinking, answer = text, ''
        thinking = thinking.replace('<think>', '').replace(EARLY_STOP.split('</think>')[0], '').strip()
        rec = {
            'role': 'reasoner', 'tag': '', 'stage': stage,
            'prompt_tokens': n_in,
            'completion_tokens': n_out,
            'think_tokens': self.lm_api.count_tokens(thinking),
            'finish_reason': finish, 'forced': forced,
            'latency': round(time.time() - t0, 3),
            'thinking': thinking, **budget_info,
        }
        self._record(rec)
        return 0, answer.strip(), rec

    def _reason(self, prompt, cap, reserve, stage, budget_info):
        return self._retry(self._reason_once, prompt, cap, reserve, stage, budget_info)

    # ---------- the DRP loop with Plan-and-Budget ----------
    def generate_inner(self, inputs, **kwargs):
        dataset = kwargs.get('dataset') or 'unknown'
        self.log_dir = os.path.join(self.base_log_dir, dataset)
        self._tls.records, self._tls.fail_box, self._tls.t0 = [], [0], time.time()
        try:
            text = ''.join(x['value'] for x in inputs if x['type'] == 'text')
            image_path = [x['value'] for x in inputs if x['type'] == 'image']
            label = self._level_by_image.get(image_path[0]) if image_path else None
            qa = {'timestamp': time.strftime('%Y%m%d_%H%M%S'), 'images': image_path, 'question': text,
                  'level_label': label, 'process': []}

            # 1. planner and observer at the same time
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_plan = ex.submit(self._in_ctx(self._plan), text, label if self.use_label_level else None)
                f_desc = ex.submit(self._in_ctx(self._observe), DESCRIBE_PROMPT, image_path, 'describe')
                plan, desc = f_plan.result(), f_desc.result()
            level = plan['level']
            bud = self._budgets(dataset, level)
            qa['process'].append({'step': 'initial_vision', 'initial_prompt': DESCRIBE_PROMPT, 'initial_answer': desc})
            qa['process'].append({'step': 'plan', 'plan': plan, 'budget': bud})
            plan_block = self._plan_block(plan)

            # 2. query rounds (same as DRP, plus plan and budget)
            history = ''
            for r in range(1, self.round + 1):
                prompt = query_prompt(text, desc, history, plan_block, bud['told_query'])
                _, resp, _ = self._reason(prompt, bud['cap_query'], self.query_reserve, f'query_r{r}',
                                          {'budget': bud['cap_query'], 'told': bud['told_query']})
                qd, _ = self.parse_json_text_with_remaining(resp)
                questions = [qd.get(f'question{i}', '') for i in range(1, 4)
                             if qd.get(f'question{i}', '')] if isinstance(qd, dict) else []
                answers = []
                for q in questions:
                    vr = self._observe(FOLLOW_UP_PROMPT.format(sub_question=q), image_path, f'observe_r{r}')
                    rd, _ = self.parse_json_text_with_remaining(vr)
                    answers.append({'focus_point': q,
                                    'answer': rd.get('answer', '') if isinstance(rd, dict) else '',
                                    'reasoning': rd.get('reasoning', '') if isinstance(rd, dict) else vr})
                qa['process'].append({'iteration': r, 'llm_prompt': prompt, '3_questions': resp, 'vlm_analysis': answers})
                history += f'\nRound {r} Analysis:\n'
                for i, a in enumerate(answers, 1):
                    history += (f"Focus Point {i}: {a['focus_point']}\n"
                                f"Reasoning Process: {a['reasoning']}\n"
                                f"Analysis Result: {a['answer']}\n\n")

            # 3. final answer with per-sub-question budgets (P&B allocate_tokens)
            subs = plan['subquestions']
            step_budgets = allocate_tokens([s['weight'] for s in subs], bud['told_final'], SCHEDULES[self.decay])
            steps_block = '\n\n'.join(
                f"{i}. {s['question']} Hint: {s['hint']} Please only think a little, and directly solve it "
                f"using up to {b} tokens." for i, (s, b) in enumerate(zip(subs, step_budgets), 1))
            prompt = final_prompt(text, desc, history, level, steps_block, bud['told_final'])
            _, answer, _ = self._reason(prompt, bud['cap_final'], self.final_reserve, 'final',
                                        {'budget': bud['cap_final'], 'told': bud['told_final'],
                                         'step_budgets': step_budgets})
            qa['process'].append({'step': 'final_answer', 'final_prompt': prompt, 'final_answer': answer})

            self._tls.n_fail = self._tls.fail_box[0]
            qa['usage'] = self.collect_usage()
            os.makedirs(self.log_dir, exist_ok=True)
            name = os.path.basename(image_path[0]) if image_path else 'noimg'
            with open(os.path.join(self.log_dir, f"{name}_{qa['timestamp']}.json"), 'w') as f:
                json.dump(qa, f, indent=4, ensure_ascii=False)

            if self._tls.n_fail >= self.retry:
                return -1, '', f'{self._tls.n_fail} failed server calls'
            if not answer:
                return 0, 'No answer (the reasoner gave no final answer).', ''
            return 0, answer, 'Succeeded!'
        finally:
            self._tls.records = None
