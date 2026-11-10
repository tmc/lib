"""Write qwen35_pretokenize.json, qwen35_ids.json and qwen35_chat.json here.

The expected values come from Hugging Face tokenizers and transformers,
implementations independent of hftokenizer, run on the tokenizer files of
nvidia/Qwen3.5-122B-A10B-NVFP4 at revision
98915d837c4e7c87ac8296d02e89de19b3207e6d. Usage:

	python gen_qwen35.py SNAPSHOT_DIR

SNAPSHOT_DIR holds tokenizer.json, tokenizer_config.json and
chat_template.jinja with the SHA-256 hashes below.

Pieces and IDs come from tokenizers.Tokenizer.from_file(tokenizer.json),
checked against transformers' Qwen3_5Tokenizer. AutoTokenizer is not the
oracle: tokenizer_config.json names Qwen2Tokenizer, which in transformers
5.12.1 replaces the file's split pattern with Qwen 2's (no \\p{M}) and adds
three audio tokens absent from tokenizer.json. The cases on which its IDs
differ are recorded as auto_tokenizer_differs. Chat strings come from
apply_chat_template, which renders chat_template.jinja.
"""

import hashlib
import itertools
import json
import os
import random
import sys

import jinja2
import tokenizers
import transformers
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from transformers.models.qwen3_5.tokenization_qwen3_5 import Qwen3_5Tokenizer

SHA256 = {
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
}
VERSIONS = {"tokenizers": "0.22.2", "transformers": "5.12.1", "jinja2": "3.1.6"}
SOURCE = "nvidia/Qwen3.5-122B-A10B-NVFP4@98915d837c4e7c87ac8296d02e89de19b3207e6d"

# Pre-tokenizer inputs. Each is NFC-normalized before splitting, as
# Tokenizer.encode does.
PRETOKENIZE = [
    "é", "é", "Amélie", "Amélie", "AMÉLIE'S", "naïve café",
    "नमस्ते", "नमस्ते दुनिया!", "हिन्दी।", "தமிழ்", "বাংলা", "ಕನ್ನಡ", "မြန်မာ", "བོད་ཡིག",
    "สวัสดีครับ", "ภาษาไทย 123", "שָׁלוֹם", "שָׁלוֹם עֲלֵיכֶם", "مَرْحَبًا", "اَلسَّلَامُ عَلَيْكُمْ",
    "Tiếng Việt", "Tiếng Việt", "Việt Nam!", "À́̂̃",
    "́", "́́", "́abc", "́!", "́!!", "́ ", "́\n", "́1",
    "!́", "!!́", "!́!", "?́a", " ́", "  ́", " ́a", "\ń",
    "\r\ńx", "\t́", "1́", "12́", "á́́", "x́y", "'́",
    "'́s", "́'s", "a'́s", " '́", "--́--", "(́)", "́⃝",
    "a⃝", "⃝", "!⃝!", " ⃝", "1⃝", "⃝⃝!",
    "❤️", "❤️!", "a❤️b", "👍🏽", "👨‍👩‍👧", "1️⃣", "#️⃣ go",
    "͏", "a͏b", "\U000e0100", "x\U000e0100", "️", " ️",
    "a\U0001e5ee", "!\U0001e5ee", "\U0001e5ee", "Z̴̡̧a̵l̶g̷o̸",
    "が", "ﾊﾞｶ", "각", "한국어́", "日本語́テキスト",
    "I'M", "WE'LL", "she'S", "it'ſ", "they'RE", "you'Ve", "I'd", "'Ś", "'s", "'S'", "x'ś",
    "don't", "DON'T", "'ll'", "''s",
    "12345", "3.14", "١٢٣", "²³", "Ⅻ", "1st", "v2.0.1",
    "a  b", "a\t\tb", "a \n\n b", "\r\n\r\n", "   ", "x   \n", "x \n  y", " ́ ́",
    " ́", "　́", " ́",
    "func main() {\n\tfmt.Println(\"héllo\")\n}\n",
    "if (a&&b) { return x->y; }",
    "def f(x):\n    return x**2  # ça\n",
    "<div class=\"naïve\">Amélie</div>",
    "SELECT * FROM t WHERE name = 'Zoë';",
    "path/to/fíle.txt",
]

# Every string of up to three runes over this alphabet: a space, a
# newline, a letter, a digit, punctuation, an apostrophe, a nonspacing,
# an enclosing and a spacing mark, and a Devanagari letter.
ALPHABET = [" ", "\n", "a", "1", "!", "'", "́", "⃝", "ि", "क"]
MAXLEN = 3

# Seeded random strings over a wider alphabet.
WIDE = ALPHABET + ["\t", "\r", "S", "s", " ", "̣", "ั", "ּ", "َ", "️", "‍", "😀", "é", "-", "2"]
RANDOM = 150

IDS = [
    "Hello, world!",
    "é", "é", "Amélie", "Amélie", "́!", "!́", " ́", "\ńx", "a⃝",
    "नमस्ते दुनिया", "สวัสดีครับ", "שָׁלוֹם עֲלֵיכֶם", "مَرْحَبًا", "Tiếng Việt",
    "❤️👍🏽👨‍👩‍👧", "1️⃣", "Z̴̡̧a̵l̶g̷o̸",
    "<|im_start|>user\nhi<|im_end|>\n", "<|im_start|>assistant\n<think>\n\n</think>\n\nok<|im_end|>",
    "<think>hmm</think>", "a<think>b", "<tool_call>\n{\"a\":1}\n</tool_call>", "<tool_response>x</tool_response>",
    "<|endoftext|>", "<|vision_start|><|image_pad|><|vision_end|>", "<|im_start", "<|fim_prefix|>x<|fim_suffix|>",
    "I'M here, WE'LL go", "12345 + 678 = 13023", "   leading", "trailing   ", "a\r\n\r\nb", "\t\tcode",
    "func main() {\n\tfmt.Println(\"héllo\")\n}\n",
    "", " ", "́",
]

LONG = (
    "The Qwen 3.5 tokenizer splits combining marks with letters: Amélie, naïve, "
    "Tiếng Việt, नमस्ते, தமிழ், สวัสดีครับ, שָׁלוֹם, مَرْحَبًا.\n\n"
    "<|im_start|>user\nWhat's 2+2? I'M CURIOUS'LL ok.<|im_end|>\n<think>\nfour\n</think>\n\n"
    "```go\nfunc add(a, b int) int {\n\treturn a + b // héllo\n}\n```\n"
    "Emoji: ❤️ 👍🏽 👨‍👩‍👧 1️⃣; marks: ́! !́ ⃝ x͏y.\r\n"
    "Numbers: 3.14159, ١٢٣, ²³, 1e-9.   \t  End.\n"
)


def strings_up_to(alphabet, n):
    out = []
    for k in range(1, n + 1):
        out += ["".join(t) for t in itertools.product(alphabet, repeat=k)]
    return out


def chat_cases():
    think = "<think>\nreason one\n</think>\n\nanswer one"
    return [
        ("single user", [{"role": "user", "content": "Hi"}], True, None),
        ("system, thinking off", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], True, False),
        ("system, thinking on", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], True, True),
        ("no generation prompt", [{"role": "user", "content": "Hi"}], False, False),
        ("history with think", [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": think},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "<think>r2</think>a2"},
        ], False, None),
        ("history then prompt", [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": think},
            {"role": "user", "content": "q2"},
        ], True, None),
        ("reasoning_content", [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "kept <think>x</think> as is", "reasoning_content": "\n  r1 \x1c\n"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "<think>\nsplit\n</think>\n\nc2", "reasoning_content": "given"},
        ], False, None),
        ("empty reasoning_content", [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "<think>\nr\n</think>\n\nc", "reasoning_content": ""},
        ], True, False),
        ("tools", [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "<think>\nneed tool\n</think>\n\ncalling"},
            {"role": "tool", "content": "r1"},
            {"role": "tool", "content": " r2 "},
            {"role": "assistant", "content": "<think>\nafter tools\n</think>\n\nsunny"},
            {"role": "tool", "content": "r3"},
        ], True, None),
        ("tool_response user is not a query", [
            {"role": "user", "content": "real query"},
            {"role": "assistant", "content": "<think>a</think>b"},
            {"role": "user", "content": "\n<tool_response>\nout\n</tool_response>\n"},
            {"role": "assistant", "content": "c"},
        ], True, None),
        ("tool first", [
            {"role": "tool", "content": "orphan"},
            {"role": "user", "content": "q"},
        ], True, None),
        ("combining marks", [
            {"role": "system", "content": "Amélie"},
            {"role": "user", "content": "नमस्ते ́! Tiếng Việt"},
            {"role": "assistant", "content": "<think>\nשָׁלוֹם\n</think>\n\nمَرْحَبًا"},
            {"role": "user", "content": "a⃝ ❤️"},
        ], True, None),
        ("python strip", [
            {"role": "system", "content": "\x1c\x1d sys \x1e\x1f"},
            {"role": "user", "content": "\x1f\t　\x85 q   \x1c"},
            {"role": "assistant", "content": "\n\n<think>\n\n r \x1c\n\n</think>\n\n\n c \x1f"},
            {"role": "user", "content": "​ q2 ​"},
        ], True, None),
        ("think edge cases", [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "abc</think>def"},
            {"role": "assistant", "content": "<think>a</think>b<think>c</think>d"},
            {"role": "assistant", "content": "plain"},
            {"role": "assistant", "content": "x<think>\n\ny\n\n</think>\n\nz"},
        ], False, None),
        ("no messages", [], True, None),
        ("no user query", [{"role": "assistant", "content": "a"}], True, None),
        ("only tool responses", [{"role": "user", "content": "<tool_response>x</tool_response>"}], True, None),
        ("system only", [{"role": "system", "content": "s"}], True, None),
        ("system not first", [{"role": "user", "content": "q"}, {"role": "system", "content": "s"}], True, None),
        ("unknown role", [{"role": "user", "content": "q"}, {"role": "developer", "content": "d"}], True, None),
    ]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def line(v):
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def write(name, header, cases):
    out = line(header)[:-1] + ',"cases":[\n' + ",\n".join(line(c) for c in cases) + "\n]}\n"
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, name), "w", encoding="utf-8") as f:
        f.write(out)


def main():
    have = {"tokenizers": tokenizers.__version__, "transformers": transformers.__version__, "jinja2": jinja2.__version__}
    if have != VERSIONS:
        sys.exit("requires %s, have %s" % (VERSIONS, have))
    (snap,) = sys.argv[1:]
    for name, want in SHA256.items():
        if sha256(os.path.join(snap, name)) != want:
            sys.exit("%s: SHA-256 mismatch" % name)

    tok = Tokenizer.from_file(os.path.join(snap, "tokenizer.json"))
    q35 = Qwen3_5Tokenizer.from_pretrained(snap)
    auto = AutoTokenizer.from_pretrained(snap)
    with open(os.path.join(snap, "tokenizer.json"), encoding="utf-8") as f:
        pre = json.load(f)["pre_tokenizer"]
    # Qwen3_5Tokenizer sets trim_offsets, which changes only offsets.
    if json.loads(q35.backend_tokenizer.to_str())["pre_tokenizer"]["pretokenizers"][0] != pre["pretokenizers"][0]:
        sys.exit("Qwen3_5Tokenizer split differs from tokenizer.json")
    header = {"source": SOURCE, "sha256": SHA256, "versions": VERSIONS}

    # Pre-tokenizer pieces, decoded from the byte-level alphabet to text.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    inverse = {chr(c): b for b, c in zip(bs, cs)}
    rng = random.Random(1)
    texts = PRETOKENIZE + strings_up_to(ALPHABET, MAXLEN)
    texts += ["".join(rng.choice(WIDE) for _ in range(rng.randint(4, 8))) for _ in range(RANDOM)]
    cases = []
    for t in texts:
        norm = tok.normalizer.normalize_str(t)
        pieces = [bytes(inverse[c] for c in p).decode("utf-8") for p, _ in tok.pre_tokenizer.pre_tokenize_str(norm)]
        if "".join(pieces) != norm:
            sys.exit("pieces do not cover %r" % t)
        cases.append([t, pieces])
    write("qwen35_pretokenize.json", dict(header, pre_tokenizer=pre), cases)

    # IDs and decodings.
    cases, differs = [], []
    for t in IDS + [LONG]:
        ids = tok.encode(t, add_special_tokens=True).ids
        if q35(t, add_special_tokens=True)["input_ids"] != ids:
            sys.exit("Qwen3_5Tokenizer IDs differ for %r" % t)
        if auto(t, add_special_tokens=True)["input_ids"] != ids:
            differs.append(t)
        cases.append({
            "text": t,
            "ids": ids,
            "decoded": tok.decode(ids, skip_special_tokens=True),
            "decoded_all": tok.decode(ids, skip_special_tokens=False),
        })
    write("qwen35_ids.json", dict(header, auto_tokenizer_differs=differs), cases)

    # Chat templates.
    with open(os.path.join(snap, "chat_template.jinja"), encoding="utf-8") as f:
        if auto.chat_template != f.read():
            sys.exit("loaded chat template differs from chat_template.jinja")
    cases = []
    for name, msgs, gen, thinking in chat_cases():
        kw = {} if thinking is None else {"enable_thinking": thinking}
        c = {"name": name, "messages": msgs, "add_generation_prompt": gen, "enable_thinking": thinking}
        try:
            text = auto.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, **kw)
        except Exception as e:
            # An empty list fails in transformers before the template runs.
            c["error"] = "%s: %s" % (type(e).__name__, e)
        else:
            c["text"] = text
            c["ids"] = tok.encode(text, add_special_tokens=True).ids
        cases.append(c)
    write("qwen35_chat.json", header, cases)


if __name__ == "__main__":
    main()
