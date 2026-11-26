# PTX synchronization check

`ptxsync.Check` parses PTX with `ptxast` and uses the existing `ptxpass` CFG.
For each kernel entry it reports a source-order diagnostic or a finite
full-CTA barrier schedule in execution order. The schedule is useful for
checking simple generated kernels while keeping unsupported protocols
visible.

A checked path contains only direct, unpredicated jumps, bounded
register operations, full-CTA barriers with immediate IDs 0 through 15,
and unconditional termination. Every participating thread follows the
same static path. The source is assumed to be legal for its target, with
ordinary instruction progress. This check covers participation. It
does not establish memory safety, liveness of other CTAs, or agreement
with compiled SASS.

`UNKNOWN` identifies unresolved predicates, participant counts, targets,
loops, instructions, or ordering requirements. `mbarrier` needs an object,
phase, arrival, and wait analysis. Async copy and proxy fences need
alias and completion analysis. Scoped atomics and fences need the scope,
address, reader/writer, and publication ordering proved together. The
presence of an acquire or release mnemonic alone is insufficient.
Those cases are diagnostics only. See the
[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar-barrier).

## Model and checking

**MODELED + TESTED.** The Lean model takes an already projected,
finite sequence of local steps and full-CTA arrivals. It proves that
an accepted schedule is nonempty, is a valid traversal, and is the only
schedule a traversal of that abstract sequence can produce. It assumes
the Go CFG projection and the PTX instruction interpretation.
The differential test uses hand-associated PTX and model inputs,
including legal barrier reuse, unreachable instructions, an unsupported
branch, an invalid ID, and a path without a barrier. It does not compare
all PTX inputs. The checker has no native hardware qualification.

From the `nvidia` module:

```sh
(cd x/isa/ptxsync/lean && lake build)
PTXSYNC_LEAN="$PWD/x/isa/ptxsync/lean/.lake/build/bin/ptxsyncmodel" \
  go test -count=1 -race ./x/isa/ptxsync
(cd x/isa/ptxsync/lean && lean-audit.sh -all -lock statements.lock)
```

The standalone Lean project uses Lean 4.35.0 and core only.
The axiom audit recorded only `propext` for all three theorems.
The Go/Lean tie rejects substitutions that raise the barrier bound
to 17 or lower it to 15. The statement lock pins the three theorem
signatures.
