# AOT deployment fixture

The Llama deployment manifest pins the facts, target device, batch
buckets, and sequence length for host-side generation. Run this from
`nvidia/x/cmd` in the repository Go workspace.

```sh
go run ./eg compile -deploy eg/internal/egcompilecmd/testdata/deploy.yaml -aot-out generated
go run ./eg compile -deploy eg/internal/egcompilecmd/testdata/deploy.yaml -aot-check generated
```

Generation writes CUDA source, a TVM-FFI header, and the JSON plan to a
new directory. Checking regenerates the artifacts and compares the bytes
with the existing directory. Stale Tile IR files named by the compiler
fail the check. Review expected fixture changes after refreshing the
checked-in SHA-256 digests for the Llama bundle and a synthetic row kernel.

```sh
go generate ./eg/internal/egcompilecmd
go test ./eg/internal/egcompilecmd -run '^TestDeploymentGolden$'
```

The manifest accepts a flat YAML mapping with `facts` and `device`
required. Relative facts paths resolve against the manifest directory.
Optional `buckets` defaults to `[1, 16, 128]`, `sequence_length` to
`1024`, and `tileir` to `false`. Use whole-line comments, plain or
double-quoted strings, and bracketed lists for buckets.

Setting `tileir: true` requires Tile IR for every kernel in every bucket.
The current plan lowerer supports row kernels within its supported dtype and operation subset. The compiler returns
an error before writing a bundle when a requested kernel cannot be
lowered. The Llama fixture exercises a mixed plan, so Tile IR export is
disabled there.

## Staged Q/K rotary projection

From `nvidia/x/cmd`, generate only the Q and K projections for the chosen
physical layer and token positions.

```sh
go run ./eg compile qk-rope -facts eg/internal/egcompilecmd/testdata/llama-3.2-1b-instruct.facts.json -layer 0 -positions 0,37 -aot-out qk-generated
go run ./eg compile qk-rope -facts eg/internal/egcompilecmd/testdata/llama-3.2-1b-instruct.facts.json -layer 0 -positions 0,37 -aot-check qk-generated
```

The receipt records the input facts hash, token positions in input row
order, and each stage's arguments, launch entry, and weight row
permutation. Supply BF16 activations from the preceding attention
normalization and map checkpoint weights to their listed leaves. The
rotary cosine and sine files contain row-major little-endian float32
values with the shapes in the input tensors. Token positions use the
nonnegative signed 32-bit ABI range. The model facts do not record a
deployment-specific context limit. Each generated CUDA source
includes an inline launch function for use in its own translation unit.
The outputs share the same interleaved position layout within each
attention head. The stages cover projection and rotary embedding through
the existing BF16 model importer. They stop before cache writes and
attention.

Add `-tileir` to both commands to include one Tile IR module per planned
kernel. The staged receipt lists their entries, exact tile-block grids,
and bindings from entry parameters to plan tensors. Apply the bindings
and execute the launches in receipt order. The CUDA launch geometry is
specific to the CUDA source.
