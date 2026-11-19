# equiv: proved kernel equivalence

`cudabin receipt` establishes that a candidate kernel matches its reference
by device parity on sampled inputs: tested. Package `equiv`, with the PTX
front end `ptxequiv`, proves it for every input and every element count the
contract allows, for elementwise kernels, bit for bit. See the package
documentation for the claim, the semantics and the trusted base.

## Labels

- **proved**: z3 answered `unsat` for the negated obligation, under the PTX
  semantics of `ptxequiv` and the contract.
- **refuted**: z3 produced a model, and a concrete run of both kernels from
  that model, by an interpreter written separately from the translator,
  reproduced the violation.
- **unknown**: anything else (timeout, unsupported instruction, a
  contraction `ptxas` may apply, a counterexample replay did not reproduce).
- **modeled**: non-overlapping buffers, full-width alignment of vector
  accesses, NaN results are `0x7fffffff` (assumed, not verified),
  one-dimensional launches, generic = global addresses.
- **tested**: the PTX-to-cubin step. `ptxas` is outside the proof.

## Run it

```text
$ cudabin equiv -ref-kernel vector_add -cand-kernel vector_add_stride64 \
    -ref-launch threads=128,elems_per_program=128 \
    -cand-launch threads=128,grid=96 \
    nvidia/x/isa/ptx/ptxequiv/testdata/elementwise.ptx \
    nvidia/x/isa/ptx/ptxequiv/testdata/elementwise.ptx
```

The exit status is 0 (proved), 1 (refuted) or 3 (unknown). z3 must be on
`PATH` or named with `-z3`. The planted-mutant gate is

```text
$ go test ./x/host/equiv ./x/isa/ptx/ptxequiv -run . -timeout 90m
```

which skips without z3 and in `-short` mode.

## Mutant table

Reference `vector_add` (block 64, one element per thread) unless noted;
fixtures are `ptxequiv/testdata/elementwise.ptx`, our own kernels compiled
by nvcc 13.0. Mutants are text edits applied by the test.

| Case | Verdict | Evidence |
|---|---|---|
| identical | proved | |
| commuted `add.f32` operands | proved | operands ordered by the term builder; NaN payloads not modeled |
| reordered loads and address arithmetic | proved | |
| block size 32 | proved | |
| block size 96, n ≤ 2^31−96 | proved | |
| grid-stride loop, 64-bit index, grid 7 | proved | loop obligations proved |
| grid-stride loop, 32-bit index, grid 7, n ≤ 2^31−1−448 | proved | |
| block size 96, n ≤ 2^31−1 | refuted | int32 index of the last block wraps negative and passes `i < n`; replay: load outside every input buffer |
| grid-stride loop, 32-bit index, n ≤ 2^31−1 | refuted | `i += stride` wraps; replay: load outside every input buffer |
| off-by-one bound (`i <= n`) | refuted | replay: access at element n |
| off-by-one bound (`i < n-1`) | refuted | replay: no thread writes element n−1 |
| wrong op (`sub` for `add`) | refuted | replay: element values differ |
| missing bounds guard | refuted | replay: out-of-bounds load |
| swapped operands of `sub` | refuted | replay: element values differ |
| `fma.rn` versus `mul.rn` + `add.rn` | refuted | replay: values differ in the last bit |
| store to shifted index | refuted | replay: store outside the output buffer |
| byte load of a 4-byte element | unknown | access width outside the class |
| `mul.f32` + `add.f32` without rounding modifiers | unknown | `ptxas` may contract them into `fma` |

## Triton vector-add candidates

The receipt run's candidates (Triton 3.7.1 tutorial `01-vector-add`, sm_121a,
`ais` `propose/tritonvecadd`) carry cubin, SASS and a launch file, not PTX.
Triton keeps the PTX in its cache; recompiling each cached PTX with Triton's
own `ptxas-blackwell` (CUDA 13.1) and flags
(`-lineinfo -suppress-debug-info -v --regAllocOptLevel=2 --gpu-name=sm_121a`)
reproduces all 49 cubins (the baseline, 46 candidates and 2 planted ones)
byte for byte, so the PTX is the cubin's source (tested). Third-party PTX
stays out of this tree.

Eight of the 49 were run against our `vector_add` (block 128, one element
per thread), each under its own `.launch`:

| Candidate | n ≤ 2^31−1 | n % 16 == 0 |
|---|---|---|
| `b128_w1_a4`, `b1024_w4_a4`, `b4096_w1_a4` | proved | |
| `tutorial`, `b256_w2_a16`, `b2048_w8_a16` | refuted: a `v4` access guarded on its first lane only reads and writes past n when n % 4 ≠ 0 | proved |
| `planted_misaligned` (offset 4) | refuted: `v4` load misaligned | refuted |
| `planted_wrongshape` (512 elements per program) | refuted: elements unwritten | |

The `a16` kernels were compiled with `tt.divisibility=16` on `n_elements`, an
assumption the `.launch` contract does not record.
