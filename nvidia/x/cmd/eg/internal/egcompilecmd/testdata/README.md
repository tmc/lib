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
