"""Command-line entry point for python3 -m cudacheck.cli."""

from __future__ import annotations

import argparse
import json
import sys

from . import CudaCheckError, inspect_contract, sass_equiv, vet_cubin


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cudacheck")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_vet = sub.add_parser("vet", help="vet a cubin launch site via cudavet cubin")
    p_vet.add_argument("cubin")
    p_vet.add_argument("--params")
    p_vet.add_argument("--offsets")
    p_vet.add_argument("--param-bytes", type=int)
    p_vet.add_argument("--smem", type=int)
    p_vet.add_argument("--regs", type=int)
    p_vet.add_argument("--block")
    p_vet.add_argument("--sass")
    p_vet.add_argument("--arch")
    p_vet.add_argument("--kernel")

    p_con = sub.add_parser("contract", help="derive SASS contract via cudabin inspect contract")
    p_con.add_argument("cubin")
    p_con.add_argument("--require", default="all")
    p_con.add_argument("--symbol")
    p_con.add_argument("--sass")
    p_con.add_argument("--arch")
    p_con.add_argument("--max-bytes", type=int)

    p_eq = sub.add_parser("equiv", help="compare two SASS or cubin files via cudabin sassequiv")
    p_eq.add_argument("before")
    p_eq.add_argument("after")
    p_eq.add_argument("--before-sass")
    p_eq.add_argument("--after-sass")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "vet":
            res = vet_cubin(
                args.cubin,
                params=args.params,
                offsets=args.offsets,
                param_bytes=args.param_bytes,
                smem=args.smem,
                regs=args.regs,
                block=args.block,
                sass=args.sass,
                arch=args.arch,
                kernel=args.kernel,
            )
            json.dump(res.raw, sys.stdout, indent=2)
            sys.stdout.write("\n")
            return res.exit_code
        if args.cmd == "contract":
            res = inspect_contract(
                args.cubin,
                require=args.require,
                symbol=args.symbol,
                sass=args.sass,
                arch=args.arch,
                max_bytes=args.max_bytes,
            )
            json.dump(res.raw, sys.stdout, indent=2)
            sys.stdout.write("\n")
            return res.exit_code
        eq = sass_equiv(
            args.before,
            args.after,
            before_sass=args.before_sass,
            after_sass=args.after_sass,
        )
        json.dump({"verdict": eq.verdict, "functions": eq.functions}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return eq.exit_code
    except (CudaCheckError, ValueError) as exc:
        sys.stderr.write(f"cudacheck: {exc}\n")
        code = getattr(exc, "exit_code", None)
        return code if isinstance(code, int) and code >= 2 else 2


if __name__ == "__main__":
    raise SystemExit(main())
