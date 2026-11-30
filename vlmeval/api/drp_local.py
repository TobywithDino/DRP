"""DRP with local vLLM servers instead of the DashScope API.

The observer (VLM) and the reasoner (LLM) each run as an OpenAI-compatible
vLLM server (see scripts/serve_drp.sh). `DRPLocal` reuses the DRP loop in
`QwenVLMultiStepAPI.generate_inner` unchanged, so the prompts and the number of
rounds are the same as in the paper. It only swaps the two clients and records
token usage and latency for every call, so we can measure where the tokens go.
"""
from __future__ import annotations

import base64
import io
import os
import threading
import time

import requests
from PIL import Image

from vlmeval.api.qwen_vl_api import QwenVLMultiStepAPI


def _image_to_data_url(path: str, max_pixels: int | None) -> str:
    """Load an image, shrink it to at most `max_pixels`, return a base64 data URL.

    DashScope caps Qwen2.5-VL images at 1280 visual tokens (1280*28*28 pixels) by
    default, so we do the same here to keep the observer input close to the paper.
    """
    img = Image.open(path)
    img = img.convert('RGB')
    w, h = img.size
    if max_pixels is not None and w * h > max_pixels:
        scale = (max_pixels / (w * h)) ** 0.5
        img = img.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


class LocalChatClient:
    """Minimal client for a vLLM OpenAI-compatible server.

    `generate_inner` has the same signature and return value as
    `Qwen2VLAPI.generate_inner` / `QwenAPI.generate_inner`, so it can be plugged
    into `QwenVLMultiStepAPI` directly.
    """

    def __init__(self,
                 role: str,
                 model: str,
                 base_url: str,
                 max_tokens: int = 2048,
                 temperature: float = 0.0,
                 top_p: float | None = None,
                 top_k: int | None = None,
                 presence_penalty: float | None = None,
                 seed: int | None = 1234,
                 enable_thinking: bool | None = None,
                 max_pixels: int | None = None,
                 timeout: int = 3600,
                 recorder=None,
                 on_fail=None,
                 verbose: bool = False):
        self.role = role
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.max_tokens = max_tokens
        self.sampling = dict(temperature=temperature)
        if top_p is not None:
            self.sampling['top_p'] = top_p
        if top_k is not None:
            self.sampling['top_k'] = top_k
        if presence_penalty is not None:
            self.sampling['presence_penalty'] = presence_penalty
        if seed is not None:
            self.sampling['seed'] = seed
        self.enable_thinking = enable_thinking
        self.max_pixels = max_pixels
        self.timeout = timeout
        self.recorder = recorder
        self.on_fail = on_fail
        self.verbose = verbose

    def _build_messages(self, inputs):
        if isinstance(inputs, str):
            inputs = [inputs]
        content, has_image = [], False
        for x in inputs:
            if isinstance(x, str):
                content.append({'type': 'text', 'text': x})
            elif x['type'] == 'text':
                content.append({'type': 'text', 'text': x['value']})
            elif x['type'] == 'image':
                has_image = True
                url = _image_to_data_url(x['value'], self.max_pixels)
                content.append({'type': 'image_url', 'image_url': {'url': url}})
            else:
                raise ValueError(f'Unknown input type: {x}')
        if not has_image:
            content = '\n'.join(c['text'] for c in content)
        return [{'role': 'user', 'content': content}]

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        try:
            r = requests.post(f'{self.base_url}/tokenize',
                              json={'model': self.model, 'prompt': text, 'add_special_tokens': False},
                              timeout=60)
            return int(r.json()['count'])
        except Exception:
            return -1

    def chat(self, messages, max_tokens: int | None = None, extra: dict | None = None, tag: str = ''):
        """Send one chat request. Returns (status, content, record)."""
        payload = {
            'model': self.model,
            'messages': messages,
            'max_tokens': max_tokens or self.max_tokens,
            **self.sampling,
        }
        if self.enable_thinking is not None:
            payload['chat_template_kwargs'] = {'enable_thinking': self.enable_thinking}
        if extra:
            payload.update(extra)
        t0 = time.time()
        try:
            r = requests.post(f'{self.base_url}/v1/chat/completions', json=payload, timeout=self.timeout)
            r.raise_for_status()
            resp = r.json()
        except Exception as err:
            if self.verbose:
                print(f'[{self.role}] request failed: {err}')
            if self.on_fail is not None:
                self.on_fail()
            return -1, '', None
        latency = time.time() - t0
        choice = resp['choices'][0]
        msg = choice['message']
        content = msg.get('content') or ''
        thinking = msg.get('reasoning_content') or msg.get('reasoning') or ''
        if not thinking and content.lstrip().startswith('<think>') and '</think>' not in content:
            # Thinking was cut at max_tokens: vLLM's qwen3 parser then returns the unfinished
            # thinking as `content`. Treat it as thinking, so it is not taken as the answer.
            thinking, content = content, ''
        usage = resp.get('usage', {}) or {}
        record = {
            'role': self.role,
            'tag': tag,
            'prompt_tokens': usage.get('prompt_tokens', 0),
            'completion_tokens': usage.get('completion_tokens', 0),
            'think_tokens': self.count_tokens(thinking) if thinking else 0,
            'finish_reason': choice.get('finish_reason'),
            'latency': round(latency, 3),
            'thinking': thinking,
        }
        if self.recorder is not None:
            self.recorder(record)
        return 0, content.strip(), record

    def generate_inner(self, inputs, **kwargs):
        status, content, record = self.chat(self._build_messages(inputs), tag=kwargs.get('tag', ''))
        return status, content, record


class DRPLocal(QwenVLMultiStepAPI):
    """DRP (observer + reasoner) with both models served by local vLLM."""

    is_api: bool = True

    def __init__(self,
                 vl_model: str = 'Qwen2.5-VL-7B-Instruct',
                 lm_model: str = 'Qwen3-4B',
                 vl_base: str | None = None,
                 lm_base: str | None = None,
                 round: int = 2,
                 enable_thinking: bool = True,
                 temperature: float = 0.0,
                 vl_max_tokens: int = 2048,
                 lm_max_tokens: int = 16384,
                 vl_max_pixels: int = 1280 * 28 * 28,
                 lm_sampling: dict | None = None,
                 log_dir: str | None = None,
                 retry: int = 10,
                 verbose: bool = False,
                 **kwargs):
        # Skip QwenVLMultiStepAPI.__init__ (it builds DashScope clients).
        super(QwenVLMultiStepAPI, self).__init__(use_custom_prompt=True, retry=retry, verbose=verbose, **kwargs)
        vl_base = vl_base or os.environ.get('DRP_VL_BASE', 'http://127.0.0.1:8001')
        lm_base = lm_base or os.environ.get('DRP_LM_BASE', 'http://127.0.0.1:8002')
        self._tls = threading.local()
        self.vl_api = LocalChatClient('observer', vl_model, vl_base, max_tokens=vl_max_tokens,
                                      temperature=temperature, max_pixels=vl_max_pixels,
                                      recorder=self._record, on_fail=self._fail, verbose=verbose)
        lm_kw = {'temperature': temperature}
        lm_kw.update(lm_sampling or {})
        self.lm_api = LocalChatClient('reasoner', lm_model, lm_base, max_tokens=lm_max_tokens,
                                      enable_thinking=enable_thinking, recorder=self._record,
                                      on_fail=self._fail, verbose=verbose, **lm_kw)
        self.retry = retry
        self.round = round
        self.base_log_dir = log_dir or os.environ.get('DRP_LOG_DIR', 'drp_logs/default')
        self.log_dir = self.base_log_dir

    # ---- usage bookkeeping (one list per worker thread = per sample) ----
    def _record(self, record):
        recs = getattr(self._tls, 'records', None)
        if recs is not None:
            recs.append(record)

    def _fail(self):
        self._tls.n_fail = getattr(self._tls, 'n_fail', 0) + 1

    def collect_usage(self):
        recs = getattr(self._tls, 'records', None) or []
        # Name each call by its place in the DRP loop:
        # describe -> query_r1 -> observe_r1 -> ... -> query_rN -> observe_rN -> final
        # (Subclasses may set `stage` themselves; then it is kept.)
        k = 0
        for r in recs:
            if r['role'] == 'reasoner':
                k += 1
                r.setdefault('stage', f'query_r{k}' if k <= self.round else 'final')
            elif r['role'] == 'observer':
                r.setdefault('stage', 'describe' if k == 0 else f'observe_r{k}')
        out = {'calls': recs}
        for role in ('observer', 'reasoner', 'planner'):
            rr = [r for r in recs if r['role'] == role]
            out[role] = {
                'n_calls': len(rr),
                'prompt_tokens': sum(r['prompt_tokens'] for r in rr),
                'completion_tokens': sum(r['completion_tokens'] for r in rr),
                'think_tokens': sum(max(r['think_tokens'], 0) for r in rr),
                'latency': round(sum(r['latency'] for r in rr), 3),
                'n_truncated': sum(r['finish_reason'] == 'length' for r in rr),
            }
        out['wall_time'] = round(time.time() - self._tls.t0, 3)
        out['n_fail'] = getattr(self._tls, 'n_fail', 0)
        return out

    def generate_inner(self, inputs, **kwargs):
        # One log folder per dataset: drp_logs/<model>/<dataset>/<index>.jpg_<time>.json
        # (run.py runs datasets one after another, so this shared attribute is safe.)
        if kwargs.get('dataset'):
            self.log_dir = os.path.join(self.base_log_dir, kwargs['dataset'])
        self._tls.records = []
        self._tls.n_fail = 0
        self._tls.t0 = time.time()
        try:
            status, answer, log = super().generate_inner(inputs, **kwargs)
            # The DRP loop moves on with an empty string when a call keeps failing
            # (e.g. a server crashed). Report that as a failure so run.py does not
            # save a broken answer, and the sample is run again with --reuse.
            if self._tls.n_fail >= self.retry:
                return -1, '', f'{self._tls.n_fail} failed server calls'
            if not answer:
                # A real model failure (e.g. thinking cut at max_tokens). Keep it as a wrong
                # answer; returning '' would make BaseAPI rerun the same greedy sample 10 times.
                return 0, 'No answer (the reasoner gave no final answer).', log
            return status, answer, log
        finally:
            self._tls.records = None
