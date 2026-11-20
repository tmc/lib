"""Reference device-parity gate digest (gate version 2), stdlib only.

Computes the gate parameters and definition digest of a receipt with a
parity section from its bytes alone, per SLICE1 §8, so a producer in any
language can check itself against the conformance vectors:

    python3 -I gate_digest.py RECEIPT.json
    python3 -I gate_digest.py --check vectors/MANIFEST.json

Canonical form is the producer's responsibility: Parse rejects receipts
whose slice-1 members are not canonical (unknown or misspelled members,
optional members written at their default, absent required members,
repeated member names). This reference checks only the last of those.
"""
import decimal
import hashlib
import json
import math
import os
import sys

GRADING = "f64_unfused_fsum_v1"
SPEC_KEYS = ("compare", "per_case", "regions", "masks", "discrimination", "comparative", "detection")


def no_dups(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("duplicate member %r" % k)
        d[k] = v
    return d


def es6_number(x):
    """ECMAScript Number::toString, as RFC 8785 requires."""
    if math.isnan(x) or math.isinf(x):
        raise ValueError("non-finite number")
    if x == 0:
        return "0"
    if x < 0:
        return "-" + es6_number(-x)
    # repr gives the shortest digits that round-trip; n is the position
    # of the decimal point relative to them.
    _, digs, e = decimal.Decimal(repr(x)).as_tuple()
    digits = "".join(map(str, digs)).rstrip("0")
    n = len(digs) + e
    k = len(digits)
    if k <= n <= 21:
        return digits + "0" * (n - k)
    if 0 < n <= 21:
        return digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return "0." + "0" * (-n) + digits
    e = n - 1
    s = digits[0] + ("." + digits[1:] if k > 1 else "")
    return s + "e" + ("+" if e >= 0 else "-") + str(abs(e))


def jcs(v):
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return es6_number(float(v))
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ",".join(jcs(e) for e in v) + "]"
    if isinstance(v, dict):
        keys = sorted(v, key=lambda s: s.encode("utf-16-be"))
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + jcs(v[k]) for k in keys) + "}"
    raise TypeError(type(v))


def digest_jcs(v):
    return "sha256:" + hashlib.sha256(jcs(v).encode("utf-8")).hexdigest()


def without(obj, key):
    return {k: v for k, v in obj.items() if k != key}


def gate_params(r):
    p = r["parity"]
    spec = {k: p[k] for k in SPEC_KEYS if k in p}
    if "detection" in spec:
        spec["detection"] = without(spec["detection"], "e_min")
    subjects = {"candidate": without(r["candidate"], "env_observed")}
    if "controls" in r:
        subjects["controls"] = [dict(c, subject=without(c["subject"], "env_observed")) for c in r["controls"]]
    return {
        "gate_version": "2",
        "grading": GRADING,
        "inputs": digest_jcs(r.get("inputs")),
        "oracles": digest_jcs({k: r[k] for k in ("oracles", "oracle_agreement") if k in r}),
        "spec": digest_jcs(spec),
        "subjects": digest_jcs(subjects),
        "claim_scope": digest_jcs(r.get("claim_scope")),
    }


def definition_digest(params):
    # GateDefinitionDigest: compact JSON, params sorted by key bytes.
    b = json.dumps({"name": "device-parity", "params": params}, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(b.encode("utf-8")).hexdigest()


def load(path):
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"), object_pairs_hook=no_dups)


def check(manifest):
    base = os.path.dirname(manifest)
    bad = 0
    for v in load(manifest):
        path = os.path.join(base, v["file"])
        if v.get("error"):
            try:
                load(path)
                print("%s: parsed (schema rejection, not checked here)" % v["name"])
            except ValueError as e:
                print("%s: rejected: %s" % (v["name"], e))
            continue
        params = gate_params(load(path))
        d = definition_digest(params)
        ok = params == v["params"] and d == v["definition_digest"]
        bad += not ok
        print("%s: %s %s" % (v["name"], "OK" if ok else "MISMATCH", d))
    return bad


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        sys.exit(1 if check(sys.argv[2]) else 0)
    params = gate_params(load(sys.argv[1]))
    print(json.dumps(params, indent=2, sort_keys=True))
    print(definition_digest(params))
