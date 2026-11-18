# `vet-triton-cubin`

Loads the public-source MIT Triton `sm_121a` vector-add cubin, verifies its
`.nv.info` launch ABI and 16-byte `.text` instruction encodings against its
`.sass` listing, derives the 6-clause SASS contract, checks a planted 4-byte
misaligned slice offset (`LDG.E.128 at add_kernel+0x120`), runs bounded SASS
equivalence parity, and prints a structured verdict.

## Run on any machine (no GPU or CUDA toolkit required)

```sh
cd examples
GOWORK=off go run ./nvidia/vet-triton-cubin
GOWORK=off go run ./nvidia/vet-triton-cubin -json
GOWORK=off go run ./nvidia/vet-triton-cubin -offset 4   # exits 1: catches 4B misalignment
```

## Live GPU float32 numerical parity (`sm_121a` under `gpu-lock`)

```sh
cd examples
GOWORK=off gpu-lock run -- go run ./nvidia/vet-triton-cubin -device
```
