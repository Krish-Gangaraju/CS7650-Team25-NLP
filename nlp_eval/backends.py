"""Real inference adapters. Local torch imports are lazy."""
import math
import os
import time
import threading
import requests


def rate_limit_metadata(res):
    try:
        return res.json().get('error', {}).get('metadata') or {}
    except (ValueError, AttributeError):
        return {}


def rate_reset_delay(res, metadata):
    headers = {str(k).lower(): v for k, v in (metadata.get('headers') or {}).items()}
    headers.update({str(k).lower(): v for k, v in res.headers.items()})
    try:
        reset = float(headers['x-ratelimit-reset'])
        if reset > 1e11:
            reset /= 1000
        delay = reset - time.time() + 1
        if math.isfinite(delay) and 0 < delay <= 300:
            return delay
    except (KeyError, ValueError, TypeError):
        pass
    return 60


class APIBackend:
    def __init__(self, spec):
        self.spec = spec
        self.key = os.getenv(spec['key_env'])
        if not self.key:
            raise RuntimeError(f'Missing {spec["key_env"]}; set it in .env')
        if spec['id'].startswith('REPLACE_'):
            raise RuntimeError('Choose an available provider model ID in config.json')
        self.thread = threading.local()
        self.pace_lock = threading.Lock()
        self.next_request = 0.0
        # Observed OpenRouter new-account limit: 20 RPM for GPT-4o.
        self.interval = 3.5 if (
            self.spec['id'] == 'openai/gpt-4o'
            and 'openrouter.ai' in self.spec['base_url']
        ) else 0.0
        if self.interval:
            print(f'API pacing {self.spec["id"]}: one request per {self.interval:g}s across all workers', flush=True)

    def wait_for_slot(self):
        with self.pace_lock:
            delay = self.next_request - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.next_request = time.monotonic() + self.interval

    def cooldown(self, delay, interval=0):
        with self.pace_lock:
            self.interval = max(self.interval, interval)
            self.next_request = max(self.next_request, time.monotonic() + delay)

    def request(self, prompt, max_tokens, logprobs=False):
        if not hasattr(self.thread, "session"):
            self.thread.session = requests.Session()
        payload = {'model': self.spec['id'], 'messages': [{'role':'user','content':prompt}], 'temperature': 0, 'max_tokens': max_tokens}
        payload.update(self.spec.get('extra', {}))
        if logprobs:
            payload.update(logprobs=True, top_logprobs=20)
        for attempt in range(5):
            try:
                self.wait_for_slot()
                res = self.thread.session.post(self.spec['base_url'].rstrip('/')+'/chat/completions', json=payload, headers={'Authorization':f'Bearer {self.key}'}, timeout=120)
                # An in-flight budget reservation can temporarily block even sequential calls.
                # Never retry an actual depleted balance or spending cap.
                transient_budget = False
                if res.status_code == 402:
                    try:
                        metadata = res.json().get('error', {}).get('metadata') or {}
                        transient_budget = (
                            metadata.get('reason') == 'in_flight_budget_exhausted'
                            or metadata.get('limit_source') == 'openrouter_in_flight_budget'
                        )
                    except (ValueError, AttributeError):
                        pass
                if transient_budget or res.status_code in (408, 429, 500, 502, 503, 504):
                    if attempt == 4:
                        raise RuntimeError(f'API exhausted retries: HTTP {res.status_code}: {res.text[:500]}')
                    fallback = 15 * (2**attempt) if transient_budget else 2**attempt
                    try:
                        delay = max(1, float(res.headers.get('Retry-After', fallback)))
                    except (ValueError, TypeError):
                        delay = fallback
                    if transient_budget:
                        delay = max(15, delay)
                    metadata = rate_limit_metadata(res) if res.status_code == 429 else {}
                    account_rpm = metadata.get('limit_source') == 'openrouter_new_account'
                    interval = 0.0
                    if account_rpm:
                        headers = {str(k).lower(): v for k, v in (metadata.get('headers') or {}).items()}
                        headers.update({str(k).lower(): v for k, v in res.headers.items()})
                        try:
                            rpm = float(headers.get('x-ratelimit-limit', 20))
                            if math.isfinite(rpm) and rpm > 0:
                                interval = 70 / rpm
                        except (ValueError, TypeError):
                            pass
                        delay = max(delay, rate_reset_delay(res, metadata))
                    # Don't retry earlier than the provider requested. Stop if too long.
                    if not math.isfinite(delay) or delay > 300:
                        raise RuntimeError(f'API requested a long retry delay ({delay}s); resume later.')
                    print(f'API HTTP {res.status_code}: retry {attempt+1}/4 in {delay:g}s', flush=True)
                    if account_rpm or transient_budget:
                        self.cooldown(delay, interval)
                    else:
                        time.sleep(delay)
                    continue
                if not res.ok:
                    raise RuntimeError(f'API HTTP {res.status_code}: {res.text[:250]}')
                obj = res.json()
                ch = obj['choices'][0]
                return ch, {'model_returned':obj.get('model'), 'provider':obj.get('provider'), 'request_id':obj.get('id'), 'finish_reason':ch.get('finish_reason'), 'usage':obj.get('usage')}
            except (requests.Timeout, requests.ConnectionError):
                if attempt == 4: raise
                time.sleep(2**attempt)
        raise RuntimeError('Unreachable')

    def generate(self, prompt, max_tokens):
        ch, meta = self.request(prompt, max_tokens)
        return ch['message'].get('content') or '', meta

    def choice_probs(self, prompt, n):
        ch, meta = self.request(prompt, 1, True)
        entries = (ch.get('logprobs') or {}).get('content') or []
        try:
            if not entries:
                raise ValueError('Provider returned no token logprobs')
            top = entries[0].get('top_logprobs') or []
            return normalized_top_logprobs(top, n), meta
        except ValueError as exc:
            exc.metadata = meta
            raise


def normalized_top_logprobs(top, n):
    """Require all labels; never invent missing probabilities from a truncated list."""
    weights = [0.] * n
    seen = set()
    for t in top:
        label = t['token'].strip()
        if len(label) == 1 and 'A' <= label <= chr(64+n) and t['token'] not in seen:
            seen.add(t['token'])
            weights[ord(label)-65] += math.exp(float(t['logprob']))
    if min(weights) <= 0:
        raise ValueError('Top logprobs do not cover all answer letters')
    return [w/sum(weights) for w in weights]


class LocalBackend:
    def __init__(self, spec):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        requested = spec.get('device', 'auto')
        self.device = ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if requested == 'auto' else requested
        revision = spec.get('revision', 'main')
        self.tokenizer = AutoTokenizer.from_pretrained(spec['id'], revision=revision)
        dtype = torch.float32 if self.device == 'cpu' else torch.float16
        kwargs = dict(revision=revision, torch_dtype=dtype)
        if spec.get('quantize_4bit'):
            if self.device != 'cuda': raise ValueError('4-bit bitsandbytes requires CUDA in this project')
            from transformers import BitsAndBytesConfig
            kwargs.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16), device_map={'':0})
        self.model = AutoModelForCausalLM.from_pretrained(spec['id'], **kwargs)
        if not spec.get('quantize_4bit'): self.model.to(self.device)
        self.model.eval()
        self.meta = {'model_returned': spec['id'], 'revision': getattr(self.model.config,'_commit_hash',None) or revision, 'device': self.device, 'dtype':str(dtype), 'quantize_4bit':bool(spec.get('quantize_4bit'))}

    def inputs(self, prompt):
        formatted = self.tokenizer.apply_chat_template([{'role':'user','content':prompt}], tokenize=False, add_generation_prompt=True)
        return self.tokenizer(formatted, add_special_tokens=False, return_tensors='pt').to(self.model.device)

    def generate(self, prompt, max_tokens):
        inputs = self.inputs(prompt)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        ids = out[0, inputs['input_ids'].shape[1]:]
        return self.tokenizer.decode(ids, skip_special_tokens=True), dict(self.meta, usage={'prompt_tokens':inputs['input_ids'].shape[1], 'completion_tokens':len(ids)})

    def choice_probs(self, prompt, n):
        inputs = self.inputs(prompt)
        groups = []
        for i in range(n):
            label = chr(65+i)
            ids = set()
            for form in (label, ' '+label):
                tokens = self.tokenizer.encode(form, add_special_tokens=False)
                if len(tokens)==1 and self.tokenizer.decode(tokens).strip()==label:
                    ids.add(tokens[0])
            if not ids: raise ValueError(f'No single-token label {label}')
            groups.append(sorted(ids))
        if len(set(t for g in groups for t in g)) != sum(map(len,groups)):
            raise ValueError('Overlapping choice token IDs')
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits[0,-1].float()
            scores = self.torch.stack([self.torch.logsumexp(logits[g],dim=0) for g in groups])
            probs = self.torch.softmax(scores, dim=0).cpu().tolist()
        return probs, self.meta


def build_backend(spec):
    if spec['backend']=='api': return APIBackend(spec)
    if spec['backend']=='local': return LocalBackend(spec)
    raise ValueError(f'Unknown backend {spec["backend"]}')
