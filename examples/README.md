# Cross-module tools

This module contains selected tools and benchmark helpers. It is not released.
Run commands from this directory; the NVIDIA module is resolved from the
adjacent checkout. Commands live under `x/cmd`.

```
go run ./x/cmd/profile2trace -spans host.spans.jsonl > host.pftrace
go run ./x/cmd/hostqualify -max-load 4
go run ./x/cmd/inferbenchhash model-directory
go run ./x/cmd/inferbenchcheck campaign.json raw-directory
```

`profile2trace` converts supplied host, Metal and Nsight traces to Perfetto.
Combining clocks requires explicit offsets; see its README.
`hostqualify` checks observed host load and optional reference throughput.
It does not qualify a GPU, kernel, or the interval between observations.
`inferbenchcheck` validates matched benchmark receipts and their retained raw
set; declarations in a receipt do not independently prove physical execution.

`internal/inferbench` supplies matched campaign, provenance and lease helpers.
The package does not implement a model backend or acquire hardware.
