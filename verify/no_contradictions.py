#!/usr/bin/env python3
"""Catch the same result stated twice with different numbers.

`check_numbers.py` checks that every printed number matches the data.  It cannot
see a number printed TWICE with two values, because it has no idea a quantity
appears in more than one place -- and each copy can be internally consistent
while the pair contradicts.

This happens when a paragraph is repeated in the main text and in the
supplement and only one copy is updated: both documents then build and pass
every per-number check while reporting the same experiment with different
values.

    python3 verify/no_contradictions.py

Two checks:

1.  DIVERGENT DUPLICATES.  Passages that share a long run of words but disagree
    on their digits.  Sharing wording is fine and often deliberate -- the
    abstract, the introduction and the conclusion are meant to quote the same
    figures -- so only a shared skeleton with DIFFERENT numbers is an error.

2.  RESULT TRIPLES.  Every win/loss/tie triple in the corpus must appear in the
    table of expected triples below.  A stale triple then fails the moment it is left behind.
"""
from __future__ import annotations

import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LATEX = os.path.join(ROOT, "latex")
FILES = ["MAIN.tex", "SUPPLEMENTARY.tex"] + [
    f"src/{i}-Section.tex" for i in range(1, 8)]

# Every win/loss/tie triple the text is allowed to state, and what it is.
TRIPLES = {
    "44/81/20": "pairwise vs search bound at 60 s, the fair baseline",
    "43/63/20": "the same, restricted to instances finished by 60 s",
    "54/71/20": "the same, projected at the measured C++ speedup",
    "135/0/10": "relaxation vs pairwise at 60 s",
    "1/18/0": "the same, on the instances still running at 60 s",
}

WINDOW = 12          # words of shared skeleton before two passages are compared
SENTENCE = re.compile(r"(?<=[.;:])\s+")


def prose(text: str) -> str:
    """Body prose only: no preamble, comments, math, macros or verbatim."""
    if "\\begin{document}" in text:
        text = text.split("\\begin{document}", 1)[1]
    text = re.sub(r"(?m)^\s*%.*$", " ", text)
    text = re.sub(r"\\(cite|ref|eqref|label|citep|citet|texttt|url)\{[^}]*\}",
                  " ", text)
    text = re.sub(r"\\csname[^\n]*", " ", text)
    # A bare number in math mode is prose, not notation: the supplement writes
    # its values as $1.218$ while the main text writes 1.218, and stripping the
    # first hid every supplement number from the comparison below.
    text = re.sub(r"\$\s*(-?\d[\d,]*\.?\d*)\s*\$", r"\1", text)
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = re.sub(r"\\[A-Za-z@]+\*?", " ", text)
    text = re.sub(r"[{}\\&_^%#~]", " ", text)
    return re.sub(r"\s+", " ", text)


NUM = re.compile(r"\d[\d,]*(?:\.\d+)?(?:/\d+)*")


def tokens(s: str):
    """(kind, value) tokens: 'w' for a word, 'n' for a number."""
    out = []
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?(?:/\d+)*|[A-Za-z]+", s):
        v = m.group(0)
        out.append(("n", v.replace(",", "")) if v[0].isdigit()
                   else ("w", v.lower()))
    return out


def skeleton_map(toks):
    """Words only, plus the token index each word came from."""
    words, where = [], []
    for i, (kind, v) in enumerate(toks):
        if kind == "w":
            words.append(v)
            where.append(i)
    return words, where


def numbers_between(toks, lo, hi):
    """The numbers appearing inside a token span -- not the whole sentence.

    Comparing whole sentences is wrong: the abstract, the introduction and the
    conclusion deliberately quote the same figures and then continue
    differently, so their trailing digits diverge without any contradiction.
    Only numbers inside the SHARED run of words are evidence of one.
    """
    return tuple(v for kind, v in toks[lo:hi + 1] if kind == "n")


def main() -> None:
    sentences = []
    for name in FILES:
        path = os.path.join(LATEX, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            body = prose(fh.read())
        for s in SENTENCE.split(body):
            s = s.strip()
            if len(s) > 40:
                sentences.append((name, s))

    problems = []

    # ---- 1. shared run of words, different numbers inside it --------------
    toks = [tokens(s) for _n, s in sentences]
    skels = [skeleton_map(tk) for tk in toks]
    index = defaultdict(list)
    for i, (words, _where) in enumerate(skels):
        for j in range(len(words) - WINDOW + 1):
            index[tuple(words[j:j + WINDOW])].append((i, j))
    reported = set()
    for _run, hits in index.items():
        if len({i for i, _j in hits}) < 2:
            continue
        for a in range(len(hits)):
            for b in range(a + 1, len(hits)):
                ia, ja = hits[a]
                ib, jb = hits[b]
                if ia == ib:
                    continue
                wa, wb = skels[ia][1], skels[ib][1]
                na = numbers_between(toks[ia], wa[ja], wa[ja + WINDOW - 1])
                nb = numbers_between(toks[ib], wb[jb], wb[jb + WINDOW - 1])
                key = (ia, ib)
                if na != nb and key not in reported:
                    reported.add(key)
                    problems.append((
                        "divergent duplicate",
                        f"{sentences[ia][0]}: {sentences[ia][1][:140]}",
                        f"{sentences[ib][0]}: {sentences[ib][1][:140]}"))

    # ---- 2. every result triple must be declared ---------------------------
    for name, s in sentences:
        for t in re.findall(r"\b\d{1,3}/\d{1,3}/\d{1,3}\b", s):
            if t not in TRIPLES:
                problems.append((
                    "undeclared result triple",
                    f"{name}: {t}",
                    "add it to TRIPLES with what it means, or correct it"))

    for kind, a, b in problems:
        print(f"  {kind}:\n      {a}\n      {b}")
    print(f"\nchecked {len(sentences)} sentences and "
          f"{len(TRIPLES)} declared result triples; "
          f"CONTRADICTIONS: {len(problems)}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
