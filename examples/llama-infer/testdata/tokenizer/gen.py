"""Write the Llama 3 tokenizer expectations in this directory.

The expected pieces and token IDs come from Hugging Face tokenizers, an
implementation independent of llama-infer. Usage:

	python gen.py LLAMA32_1B_TOKENIZER_JSON LLAMA3_8B_TOKENIZER_JSON

The inputs are cases.json and the two tokenizer.json files. The outputs
are hf_ids.json (token IDs) and, in hf/hftokenizer/testdata,
llama3_pretokenize.json (pre-tokenizer pieces of every case and of every
string of up to 4 runes over a small alphabet).
"""

import hashlib
import itertools
import json
import os
import sys

import tokenizers
from tokenizers import Tokenizer

ALPHABET = [" ", "\t", "\n", "\r", "\x85", "\u00a0", "\u2028", "\u3000", "a", "s", "1", ".", "'"]
MAXLEN = 4
BOS = 128000


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    paths = {"llama-3.2-1b": sys.argv[1], "llama-3-8b": sys.argv[2]}
    with open(os.path.join(here, "cases.json"), encoding="utf-8") as f:
        cases = json.load(f)

    toks = {name: Tokenizer.from_file(p) for name, p in paths.items()}
    pre = None
    for p in paths.values():
        with open(p, encoding="utf-8") as f:
            cfg = json.load(f)["pre_tokenizer"]
        if pre is not None and cfg != pre:
            sys.exit("pre_tokenizer differs between tokenizer files")
        pre = cfg

    texts = [c["text"] for c in cases]
    for n in range(1, MAXLEN + 1):
        texts += ["".join(t) for t in itertools.product(ALPHABET, repeat=n)]
    pt = toks["llama-3.2-1b"].pre_tokenizer
    pieces = [[t, [p for p, _ in pt.pre_tokenize_str(t)]] for t in texts]
    pretokenize = os.path.join(here, "../../../../hf/hftokenizer/testdata/llama3_pretokenize.json")
    with open(pretokenize, "w", encoding="utf-8") as f:
        json.dump({"pre_tokenizer": pre, "cases": pieces}, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")

    out = {
        "generator": "tokenizers " + tokenizers.__version__,
        "tokenizers": {name: {"sha256": sha256(p)} for name, p in paths.items()},
        "cases": [],
    }
    for c in cases:
        ids = {}
        for name, tok in toks.items():
            got = tok.encode(c["text"], add_special_tokens=False).ids
            full = tok.encode(c["text"]).ids
            if full != [BOS] + got:
                sys.exit("%s %s: encode with BOS is not BOS + ids" % (name, c["name"]))
            if tok.decode(got, skip_special_tokens=False) != c["text"]:
                sys.exit("%s %s: decode does not round-trip" % (name, c["name"]))
            ids[name] = got
        out["cases"].append({"name": c["name"], "ids": ids})
    with open(os.path.join(here, "hf_ids.json"), "w", encoding="utf-8") as f:
        cases = out.pop("cases")
        f.write(json.dumps(out)[:-1] + ', "cases": [\n')
        f.write(",\n".join(json.dumps(c, separators=(",", ":")) for c in cases))
        f.write("\n]}\n")


if __name__ == "__main__":
    main()
