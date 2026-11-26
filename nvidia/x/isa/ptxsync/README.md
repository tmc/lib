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
The general `Check` entry point reports those cases as diagnostics.

## Finite protocol checks

`CheckProtocol` recognizes three finite idioms. Each participant's
instruction path is straight-line, with an explicit `.reqntid 1,1,1`.
The source must be legal for its target with ordinary instruction
progress. The named objects must be exclusive to the selected
participants. For `SharedAsyncCopy`, the caller must attest to one CTA
and no competing global destination writer through `ProtocolPremises`.
The PTX thread-count directive supplies the threads per CTA. Addresses are direct symbols with no offset.

| Idiom | Checked property |
| --- | --- |
| `CTAMBarrier` | A single, initially uninitialized local shared object is initialized to one arrival. The same thread makes that arrival and tests its returned primary-phase token against the same object. It has no async transactions or subsequent phase. The matcher does not require later code to act on wait success. |
| `SharedAsyncCopy` | A 16-byte shared store precedes a generic-to-async proxy fence for shared CTA memory. The bulk copy uses the named shared source and a separate named global destination. A group commit and full wait follow the copy. The check covers completion for the issuing thread. |
| `GridPublication` | A publisher stores a scalar payload, then publishes a one-shot flag at GPU scope with a release store or an exchange that includes release semantics. A subscriber acquires the same flag at GPU scope and reads the payload only when its test observes publication. The flag starts at zero. Each entry runs once with one CTA on the same GPU. The payload check is conditional on observation and gives no scheduling or progress guarantee. |

`CheckProtocol` accepts only those shapes. It reports UNKNOWN on
unresolved state, participant, identity, phase, extent, or scope.
Each finite matcher has a separate model and tested tie described
below. The ordering rules come from the
[NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html).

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
The original schedule theorems use only `propext`.
The Go/Lean tie rejects substitutions that raise the barrier bound
to 17 or lower it to 15. The statement lock pins the three theorem
signatures.


## Grid publication model

**MODELED + TESTED.** The model operates on a projection of the
fixed publisher and subscriber paths. Its Boolean check is equivalent
to the predicate requiring distinct flag and payload names, a supported
GPU-scoped release form and acquire on the same flag, the value-one
test using the acquired register, and a positive guard on the read of
the same payload. Its second theorem shows that an acquire supplying
the value for that guard observed the publication. The theorem's
exhaustive flag origins are an initial zero and the single publisher.

The flag and payload must designate disjoint scalar global objects.
Each entry runs once with one CTA and one thread on the same GPU. The
flag initially holds zero. No other agent accesses these objects during
the protocol. The checked source shape supplies the register and
predicate links. The PTX memory model supplies release/acquire ordering
once the read-from edge is known. The Lean model does not establish the
PTX parser or Go projection for arbitrary input, runtime launch
configuration, progress, or SASS behavior.

`TestLeanPublication` compares independent PTX and model fixtures for
three supported release forms and twelve changes to order, scope,
identity, values, or guard dataflow. The same test detects a Go mutation
that accepts a negative guard and one that rejects an acquire-release
exchange. The theorem lock includes both publication theorems. Their
axiom audit recorded only `propext` and `Quot.sound`.


## Async-copy model

**MODELED + TESTED.** The abstract trace moves from empty to staged,
fenced, issued, committed, and completed. The Lean theorem proves
that acceptance supplies both launch attestations, identical shared
object identity, the 16-byte extent, a wait limit of zero groups, and
a valid traversal of those transitions. The accepted steps are a
fixed sequence of one issuing thread.

The source-level claim requires legal PTX, valid aligned and distinct
source and destination objects, one CTA with one thread, no
competing accesses, and normal progress. The runtime attestations
supply facts absent from the source. The interpretation of store,
proxy fence, and bulk-group operations comes from the PTX ISA. The
Lean theorem does not establish those hardware effects.

`TestLeanAsyncCopy` compares independent PTX and model fixtures for
the complete protocol, an equivalent wait literal, and eight changes
to launch premises, fencing, object identity, extent, or completion
order. The tie detects permissive acceptance of a generic fence in
place of the proxy fence and restrictive rejection of a hexadecimal
spelling of zero. The axiom audit recorded only `propext` and
`Quot.sound` for the async-copy theorem.


## Mbarrier lifetime model

**MODELED + TESTED.** The Lean model relates a fresh object to one
initialization with an expected count of one, a synchronous arrival
that creates an opaque token, and a test on the same object with that
token. Its theorem proves that acceptance supplies the explicit
one-thread CTA condition and a valid traversal of this abstract
lifetime. The model tracks token identity, with no assumption about
its bit representation.

Each CTA has one thread and its own properly aligned shared object.
The object starts fresh, with no competing access or tracked async
transaction. The tested instruction consumes the phase identity from
the unchanged register defined by the immediately preceding arrival.
The PTX ISA supplies instruction and memory semantics. The model
covers one phase and does not infer a wait result, useful progress,
reuse, or safety once another operation invalidates the object.

`TestLeanMBarrier` includes two accepted constant spellings and nine
negative cases spanning participant count, lifetime, object identity,
and stale or clobbered tokens. The tie detects acceptance of a
foreign token and rejection of a hexadecimal spelling of one. The axiom
audit recorded only `propext` and `Quot.sound` for the mbarrier theorem.
