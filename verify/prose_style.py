#!/usr/bin/env python3
"""Check the method's prose against the writing rules of the text.

The rules are: every section tells a connected story; no idiom, no metaphor, no
phrasal verb; no programming jargon; simple academic English with American
spelling, readable by someone outside the field.

Reading for these does not scale, because the eye stops seeing a word it has
already read many times.  The closed classes (jargon words, idioms, phrasal
verbs, British spellings) are therefore listed here and checked mechanically.

    python3 verify/prose_style.py

Only prose is checked.  Table bodies, figure paths, citation keys, labels and
verbatim text are removed first, since a solver name or a file name is not
prose and must not be rewritten to satisfy a rule about writing.
"""
from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LATEX = os.path.join(ROOT, "latex")

FILES = ["MAIN.tex", "SUPPLEMENTARY.tex"] + [
    f"src/{i}-Section.tex" for i in range(1, 8)]

# British spelling -> the American form the text uses
BRITISH = {
    # -ise/-isation verbs a technical document actually uses.  Words where -ise is
    # correct in American English too (otherwise, precise, revise, comprise,
    # surprise, exercise, devise, arise, promise, premise, expertise) are
    # deliberately absent, which is why this is a list and not a regex.
    "randomise": "randomize", "discretise": "discretize",
    "parameterise": "parameterize", "linearise": "linearize",
    "factorise": "factorize", "quantise": "quantize",
    "synthesise": "synthesize", "initialise": "initialize",
    "finalise": "finalize", "prioritise": "prioritize",
    "standardise": "standardize", "formalise": "formalize",
    "visualise": "visualize", "categorise": "categorize",
    "criticise": "criticize", "specialise": "specialize",
    "penalise": "penalize", "stabilise": "stabilize",
    "regularise": "regularize", "hypothesise": "hypothesize",
    "authorise": "authorize", "memorise": "memorize",
    "organisation": "organization", "normalisation": "normalization",
    "optimisation": "optimization", "generalisation": "generalization",
    "discretisation": "discretization", "parameterisation": "parameterization",
    "initialisation": "initialization", "visualisation": "visualization",
    "characterisation": "characterization", "specialisation": "specialization",
    "learnt": "learned", "spelt": "spelled", "burnt": "burned",
    "dreamt": "dreamed", "leapt": "leaped", "spoilt": "spoiled",
    "fulfil": "fulfill", "instil": "instill", "distil": "distill",
    "enrol": "enroll", "skilful": "skillful", "instalment": "installment",
    "counsellor": "counselor", "marvellous": "marvelous",
    "analogue": "analog", "storey": "story", "aluminium": "aluminum",
    "behaviour": "behavior", "colour": "color", "favour": "favor",
    "neighbour": "neighbor", "centre": "center", "metre": "meter",
    "litre": "liter", "fibre": "fiber", "defence": "defense",
    "licence": "license", "practise": "practice", "programme": "program",
    "catalogue": "catalog", "analyse": "analyze", "analysed": "analyzed",
    "optimise": "optimize", "optimised": "optimized",
    "generalise": "generalize", "generalised": "generalized",
    "normalise": "normalize", "normalised": "normalized",
    "summarise": "summarize", "summarised": "summarized",
    "utilise": "utilize", "minimise": "minimize", "maximise": "maximize",
    "characterise": "characterize", "emphasise": "emphasize",
    "recognise": "recognize", "organise": "organize",
    "modelling": "modeling", "modelled": "modeled",
    "labelling": "labeling", "labelled": "labeled",
    "travelling": "traveling", "travelled": "traveled",
    "cancelled": "canceled", "grey": "gray", "whilst": "while",
    "amongst": "among", "judgement": "judgment",
    "acknowledgement": "acknowledgment", "towards": "toward",
}

# phrasal verbs: a verb whose meaning changes with its particle
PHRASAL = [
    # idiomatic phrasal verbs, where the particle changes the meaning.  Verb +
    # preposition combinations that are ordinary academic English -- rely on,
    # account for, result in, consist of, refer to, lead to, depend on, build
    # on, based on -- are deliberately absent.
    "set out", "sets out", "setting out", "lay out", "lays out", "laid out",
    "bring in", "brings in", "brought in", "take up", "takes up", "took up",
    "come down to", "comes down to", "came down to",
    "carry over", "carries over", "carried over",
    "hold back", "holds back", "held back",
    "single out", "singles out", "singled out",
    "map out", "maps out", "mapped out", "draw on", "draws on", "drew on",
    "hinge on", "hinges on", "hinged on", "bear out", "bears out", "borne out",
    "play out", "plays out", "played out", "pan out", "pans out",
    "level off", "levels off", "taper off", "tapers off",
    "drop off", "drops off", "fall off", "falls off",
    "ramp up", "ramps up", "scale up", "scales up", "scale down", "scales down",
    "roll out", "rolls out", "spell out", "spells out", "spelled out",
    "work through", "works through", "worked through",
    "tease out", "teases out", "teased out", "flesh out", "fleshes out",
    "iron out", "irons out", "smooth over", "gloss over", "glosses over",
    "brush aside", "set aside", "sets aside", "put aside",
    "zero in", "zeroes in", "home in", "homes in", "homed in",
    "stack up", "stacks up", "line up", "lines up",
    "match up", "matches up", "pair up", "split up", "splits up",
    "break up", "breaks up", "tie up", "ties up", "wrap up", "wraps up",
    "sum up", "sums up", "summed up", "round out", "rounds out",
    "fill in", "fills in", "fill out", "pull out", "pulls out",
    "push back", "pushes back", "stand up", "stands up",
    "back up", "backs up", "backed up", "follow up", "catch up", "keep up",
    "look into", "looks into", "looked into", "shut down", "shuts down",
    "carry out", "carried out", "carries out", "carrying out",
    "set up", "sets up", "setting up", "come up with", "came up with",
    "figure out", "figures out", "figured out", "point out", "points out",
    "pointed out", "break down", "breaks down", "broke down",
    "rule out", "rules out", "ruled out", "bring about", "brings about",
    "turn out", "turns out", "turned out", "end up", "ends up", "ended up",
    "give up", "gives up", "gave up", "take on", "takes on", "took on",
    "put forward", "puts forward", "work out", "works out", "worked out",
    "sort out", "sorts out", "run into", "runs into", "ran into",
    "fall back", "falls back", "fell back", "hold up", "holds up",
    "make up", "makes up", "made up", "pick up", "picks up", "picked up",
    "go through", "goes through", "went through", "come across",
    "comes across", "came across", "boil down", "boils down",
    "tease apart", "teases apart", "drill down", "tie in", "ties in",
    "knock out", "wipe out", "wipes out", "blow up", "cut down",
    "add up", "adds up", "added up", "leave out", "leaves out", "left out",
    "throw away", "throws away", "thrown away", "look at", "looks at",
    "looked at", "get around", "gets around", "narrow down", "narrows down",
]

# idiom and metaphor
IDIOM = [
    "tells a story", "paints a picture", "a window into", "the whole picture",
    "the big picture", "at face value", "a red herring", "a straw man",
    "the acid test", "the litmus test", "hand-wave", "hand waving",
    "ballpark", "the crux", "at the heart of", "cornerstone", "backbone",
    "workhorse", "bread and butter", "cut both ways", "the jury is out",
    "the devil is in", "black box", "white box", "plug in", "drop-in",
    "smoke test", "toy example", "toy problem", "landscape of",
    "a flavor of", "vanilla", "harvest", "in the same vein", "by the same token",
    "the name of the game", "par for the course", "a leg up", "an edge over",
    "head to head", "neck and neck", "hands down", "no silver lining",
    "bottom line", "silver bullet", "low-hanging fruit", "low hanging fruit",
    "elephant in the room", "in a nutshell", "at the end of the day",
    "hand in hand", "sheds light", "shed light", "shedding light",
    "paves the way", "pave the way", "opens the door", "open the door",
    "lion's share", "a stone's throw", "under the hood", "out of the box",
    "gold standard", "sanity check", "in the wild", "off the shelf",
    "on par", "a far cry", "bird's eye", "the tip of the iceberg",
    "double-edged sword", "moving target", "uphill battle", "free lunch",
    "cherry-pick", "cherry pick", "rule of thumb", "back of the envelope",
    "apples to apples", "night and day", "hits a wall", "hit a wall",
    "the sweet spot", "sweet spot", "playing field", "in the same breath",
    "goes hand", "sits on top", "buys us", "buys you", "pays off",
    "carte blanche", "moves the needle", "the whole story",
]

# programming and engineering jargon that has a plain-English equivalent
JARGON = [
    # NOTE: "null" (null hypothesis, degree-preserving null), "bottleneck"
    # (a graph structure), "runtime", "process", "library", "revision" and
    # "pseudocode" are legitimate here and must NOT be listed.
    "toggle", "monkey-patch", "singleton", "polymorphism", "typo",
    "executable", "command line", "shell script", "environment variable",
    "dependency injection", "getter", "setter", "callback", "mutex",
    "garbage collection", "memory leak", "segfault", "core dump",
    "hash map", "print statement",
    "worker", "workers", "thread pool", "boolean", "refactor", "refactored",
    "hardcode", "hardcoded", "hard-coded", "debug", "debugged", "repo",
    "codebase", "config", "configs", "param",
    "params", "args", "stdout", "stderr", "hashmap",
    "for loop", "while loop", "boolean flag",
    "wrapper", "backend", "back-end", "frontend", "front-end", "regex",
    "boilerplate", "deprecate", "deprecated", "monkey patch", "edge case",
    "corner case", "codepath", "code path", "call site", "stack trace",
    "null pointer", "off by one", "off-by-one", "unit test", "test suite",
    "git commit", "git branch", "merge conflict",
    "pull request", "runtime error", "type error", "linter", "lint",
    "docstring", "namespace", "iterate over", "loop over", "instantiate",
    "instantiated", "serialize", "deserialize", "parse the", "parsing the",
]


def prose(text: str) -> list[tuple[int, str]]:
    """Return (line number, prose) for the lines that carry running text."""
    out = []
    verbatim = False
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("\\begin{verbatim}") or s.startswith("\\begin{lstlisting}"):
            verbatim = True
        if verbatim:
            if s.startswith("\\end{verbatim}") or s.startswith("\\end{lstlisting}"):
                verbatim = False
            continue
        if s.startswith("%") or not s:
            continue
        # a generated table body, a file path, a citation key, a label, a
        # command name and verbatim text are not prose
        s = re.sub(r"\\csname[^\n]*", " ", s)
        s = re.sub(r"\\(cite|ref|eqref|label|citep|citet|input)\{[^}]*\}", " ", s)
        s = re.sub(r"\\texttt\{[^}]*\}", " ", s)
        s = re.sub(r"\\url\{[^}]*\}", " ", s)
        s = re.sub(r"\$[^$]*\$", " ", s)
        s = re.sub(r"\\[A-Za-z@]+", " ", s)
        s = re.sub(r"[{}\\&_^%#]", " ", s)
        if s.strip():
            out.append((i, s))
    return out


def main() -> None:
    findings = []
    for name in FILES:
        path = os.path.join(LATEX, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for lineno, text in prose(fh.read()):
                low = text.lower()
                for word, american in BRITISH.items():
                    if re.search(rf"\b{word}\b", low):
                        findings.append((name, lineno, "spelling",
                                         f"{word} -> {american}", text))
                for phrase in PHRASAL:
                    if re.search(rf"\b{re.escape(phrase)}\b", low):
                        findings.append((name, lineno, "phrasal verb",
                                         phrase, text))
                for phrase in IDIOM:
                    if re.search(rf"\b{re.escape(phrase)}\b", low):
                        findings.append((name, lineno, "idiom", phrase, text))
                for phrase in JARGON:
                    if re.search(rf"\b{re.escape(phrase)}\b", low):
                        findings.append((name, lineno, "jargon", phrase, text))

    for name, lineno, kind, hit, text in findings:
        print(f"  {name}:{lineno}  {kind}: {hit}")
        print(f"      {text[:120]}")
    print(f"\nSTYLE VIOLATIONS: {len(findings)}")
    if findings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
