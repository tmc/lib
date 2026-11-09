"""Write llama3_pretokenize.json in this directory.

The expected pieces come from Hugging Face tokenizers 0.23.3, an
implementation independent of hftokenizer. Usage:

	python gen_llama3_pretokenize.py CASES_JSON LLAMA32_1B_TOKENIZER_JSON LLAMA3_8B_TOKENIZER_JSON

CASES_JSON is examples/llama-infer/testdata/tokenizer/cases.json. The
two tokenizer files must have the same pre_tokenizer. The output holds
the pre-tokenizer pieces of every case and of every string of up to 4
runes over a small alphabet, one case per line, so a change diffs per
case.
"""

import itertools
import json
import os
import sys

import tokenizers
from tokenizers import Tokenizer

ALPHABET = [" ", "\t", "\n", "\r", "\x85", " ", " ", "　", "a", "s", "1", ".", "'"]
MAXLEN = 4


def main():
    if tokenizers.__version__ != "0.23.3":
        sys.exit("requires tokenizers==0.23.3")
    cases_path, *paths = sys.argv[1:]
    with open(cases_path, encoding="utf-8") as f:
        cases = json.load(f)
    pre = None
    for p in paths:
        with open(p, encoding="utf-8") as f:
            cfg = json.load(f)["pre_tokenizer"]
        if pre is not None and cfg != pre:
            sys.exit("pre_tokenizer differs between tokenizer files")
        pre = cfg

    texts = [c["text"] for c in cases]
    for n in range(1, MAXLEN + 1):
        texts += ["".join(t) for t in itertools.product(ALPHABET, repeat=n)]
    pt = Tokenizer.from_file(paths[0]).pre_tokenizer
    lines = [json.dumps([t, [p for p, _ in pt.pre_tokenize_str(t)]], ensure_ascii=False, separators=(",", ":")) for t in texts]
    out = '{"pre_tokenizer":%s,"cases":[\n%s\n]}\n' % (
        json.dumps(pre, ensure_ascii=False, separators=(",", ":")),
        ",\n".join(lines),
    )
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "llama3_pretokenize.json"), "w", encoding="utf-8") as f:
        f.write(out)


if __name__ == "__main__":
    main()
