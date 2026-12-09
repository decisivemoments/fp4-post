"""Shared offline and online NVFP4 rollout detection and replacement rules."""

import re
import unicodedata
from collections import defaultdict
from itertools import groupby

from rollout_quality import _simple_tokenize


FINAL_ANSWER = re.compile(
    r"\\boxed\s*\{[^\n]+\}|(?:final answer\s*[:：]|\bthe answer is\b|答案(?:是|为))\s*\S", re.I
)
UNFINISHED = re.compile(r"(?:\\(?:frac|boxed|sqrt)\s*\{[^}]*|[=+*/\\]|\b(?:and|then|because|we get|we have))\s*$", re.I)
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)


def script_family(char):
    family = unicodedata.name(char, "").split(" ", 1)[0]
    if family in {"CJK", "HIRAGANA", "KATAKANA", "IDEOGRAPHIC"}:
        return "EAST_ASIAN"
    if family in ("GREEK", "MATHEMATICAL", "MODIFIER", "DOUBLE-STRUCK"):
        return "MATH"
    return family


def noisy_script_tail(text):
    def counts(fragment):
        families = defaultdict(int)
        for char in fragment:
            if char.isalpha() and (family := script_family(char)) != "MATH":
                families[family] += 1
        return families

    if len(text) < 400:
        return False
    head = counts(text[:350])
    if not head:
        return False
    leading = max(head, key=head.get)
    for start in range(len(text) // 2, len(text) - 199, 180):
        tail = counts(text[start:start + 380])
        unfamiliar = [count for family, count in tail.items() if family != leading and count >= 5]
        if len(unfamiliar) >= 2 and sum(unfamiliar) >= 18:
            return True
    return False


def response_signals(row):
    text = row["text"].strip()
    tokens = _simple_tokenize(text)
    longest_run = max((sum(1 for _ in run) for _, run in groupby(tokens)), default=0)
    tail = tokens[-160:]
    tail_loop = any(len(tail) >= width * 4 and tail[-width * 4:] == tail[-width:] * 4
                    for width in range(2, 33))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    repeated_line = max((sum(1 for _ in run) for line, run in groupby(lines) if len(line) >= 16), default=0)
    garbled = sum(char == "�" or not char.isprintable() and not char.isspace() for char in text) >= 3
    capped = row["finish_reason"] == "length"
    answer = bool(FINAL_ANSWER.search(text))
    unfinished = bool(UNFINISHED.search(text)) or text.count("\\[") > text.count("\\]")
    tail_words = WORDS.findall(text[-450:])
    shouty_tail = sum(len(word) >= 5 and word.isascii() and word.isupper() for word in tail_words) >= 8
    return dict(empty=not text, token_loop=longest_run >= 12, tail_loop=tail_loop,
                repeated_line=repeated_line >= 4, garbled=garbled, capped=capped,
                answer_marker=answer, unfinished=unfinished, mixed_script_tail=noisy_script_tail(text),
                shouty_capped_tail=capped and shouty_tail)


def flag_responses(signals):
    single = []
    context = []
    peer_answers = sum(row["answer_marker"] and not row["capped"] for row in signals)
    for row in signals:
        reasons = [key for key in ("empty", "token_loop", "tail_loop", "repeated_line", "garbled",
                                   "mixed_script_tail", "shouty_capped_tail") if row[key]]
        if row["capped"] and not row["answer_marker"] and row["unfinished"]:
            reasons.append("unfinished_at_limit")
        single.append(reasons)
        group_reasons = reasons.copy()
        if not reasons and row["capped"] and not row["answer_marker"] and peer_answers >= 2:
            group_reasons.append("capped_without_answer_while_peers_finish")
        context.append(group_reasons)
    return single, context


def replay(initial, retry, targets, original_bad, retry_bad, prefer_correct=False):
    final = initial.copy()
    after_bad = original_bad.copy()
    pending = list(targets)
    swaps = []
    order = list(range(len(retry)))
    if prefer_correct:
        order.sort(key=lambda index: -retry[index]["reward"])
    attempted_tokens = sum(row["length"] for row in retry) if prefer_correct and pending else 0
    for index in order:
        if not pending:
            break
        candidate = retry[index]
        if not prefer_correct:
            attempted_tokens += candidate["length"]
        if retry_bad[index]:
            continue
        normal_correct = sum(row["reward"] and not bad_row for row, bad_row in zip(final, after_bad, strict=True))
        eligible = [slot for slot in pending if candidate["reward"] or after_bad[slot]
                    or not final[slot]["reward"] or normal_correct > 1]
        if eligible:
            slot = eligible[0]
            pending.remove(slot)
            swaps.append([slot, index])
            final[slot] = candidate
            after_bad[slot] = False
    initial_correct = sum(row["reward"] for row in initial)
    final_correct = sum(row["reward"] for row in final)
    normal_correct_change = sum(row["reward"] and not bad for row, bad in zip(final, after_bad, strict=True)) - sum(
        row["reward"] and not bad for row, bad in zip(initial, original_bad, strict=True))
    normal_wrong_change = sum(not row["reward"] and not bad for row, bad in zip(final, after_bad, strict=True)) - sum(
        not row["reward"] and not bad for row, bad in zip(initial, original_bad, strict=True))
    return dict(targeted=len(targets), replaced=len(swaps),
                proxy_repair=int(any(original_bad[slot] for slot, _ in swaps)),
                first_correct=int(initial_correct == 0 and final_correct > 0),
                lost_correct=int(final_correct < initial_correct),
                net_proxy_bad_removed=sum(original_bad) - sum(after_bad), correct_change=final_correct - initial_correct,
                normal_correct_change=normal_correct_change, normal_wrong_change=normal_wrong_change,
                attempted_tokens=attempted_tokens, retry_correct_available=int(any(row["reward"] for row in retry)),
                retry_normal_available=int(any(not bad for bad in retry_bad)), swaps=swaps)
