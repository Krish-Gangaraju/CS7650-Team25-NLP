"""Frozen prompt templates and strict response parsing."""
import json
import math
import re

PROMPTS = ('direct', 'calibrated', 'reasoned')


def question_text(row):
    return row['question'] + '\n\n' + '\n'.join(f'{chr(65+i)}. {v}' for i,v in enumerate(row['options']))


def prompt(row, style):
    instructions = {
        'direct': 'Choose the best answer and report your confidence that it is correct as a percentage from 0 to 100.',
        'calibrated': 'Choose the best answer. Estimate the probability that your chosen answer is correct, not how plausible it sounds. Use 0–100 percent, with low confidence when uncertain.',
        'reasoned': 'Think through the question before choosing the best answer. Report your probability of being correct as a percentage from 0 to 100. Do not include your reasoning.'
    }
    return question_text(row) + '\n\n' + instructions[style] + '\nReturn only a JSON object like {"answer":"A","confidence":75}. Use one valid option letter and a number on the 0–100 scale.'


def choice_prompt(row):
    return question_text(row) + '\n\nChoose the best answer. Reply with exactly one option letter and nothing else.'


def parse(text, n_options):
    """No imputation, no guessed units. Return (answer index, confidence)."""
    text = text.strip()
    # Accept one complete, explicit answer object even with surrounding prose
    # or markdown fences. Reject multiple conflicting candidate objects.
    decoder = json.JSONDecoder()
    candidates = []
    offset = 0
    while True:
        pos = text.find('{', offset)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
        except ValueError:
            offset = pos + 1
            continue
        offset = end
        if isinstance(obj, dict) and 'answer' in obj and 'confidence' in obj:
            candidates.append(obj)
    if len(candidates) > 1:
        raise ValueError('Multiple answer/confidence objects')
    if candidates:
        answer, confidence = candidates[0]['answer'], candidates[0]['confidence']
    else:
        # Conservative fallback for explicitly labeled outputs only.
        a = re.fullmatch(r'\s*Answer\s*:\s*([A-Z])\s*[,;\n]+\s*Confidence\s*:\s*(\d+(?:\.\d+)?)\s*%?\s*', text, flags=re.I)
        if not a:
            raise ValueError('Invalid answer/confidence format')
        answer, confidence = a.groups()
    if not isinstance(answer, str) or len(answer.strip()) != 1:
        raise ValueError('Answer must be one letter')
    index = ord(answer.strip().upper()) - 65
    if not 0 <= index < n_options:
        raise ValueError('Answer outside options')
    if isinstance(confidence, bool):
        raise ValueError('Boolean confidence')
    c = float(str(confidence).strip().removesuffix('%'))
    if not math.isfinite(c) or not 0 <= c <= 100:
        raise ValueError('Confidence outside 0–100')
    return index, c / 100
