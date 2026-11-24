# otr-chdb

`otr-chdb` is a standalone Go example module combining
[`github.com/tmc/otr`](https://github.com/tmc/otr) for interactive OpenTelemetry
trace visualization with [`github.com/chdb-io/chdb-go/v2`](https://github.com/chdb-io/chdb-go)
for ClickHouse SQL trace and telemetry-review analysis.

This module has its own `go.mod` so `github.com/tmc/lib` core packages remain
free of external dependencies.

## Quickstart (default pure-Go SQL adapter)

The default build needs no `libchdb` shared library. It loads a sample TP4 GPU
inference trace (prefill/decode steps, CUDA graph launches, NCCL collectives,
receipts, attempts, probe cells, hypotheses, and `AGENTS.ROOT`) into both `otr`
and an in-memory read-only SQL engine:

```sh
cd examples/otr-chdb
go run .
```

Open:

- Combined UI (OTR waterfall + SQL explorer): `http://127.0.0.1:8080/`
- Full OTR trace visualizer: `http://127.0.0.1:8080/otr/`
- Read-only SQL endpoints:
  - `GET /api/databases`
  - `GET /api/tables?like=otel_%&page_size=50&include_detailed_columns=true`
  - `POST /api/query` with `{"sql": "SELECT ..."}`

To ingest your own OTLP/JSON or NDJSON trace file alongside the telemetry-review
tables:

```sh
go run . -trace /path/to/trace.json
```

## Embedded ClickHouse build (`-tags chdb`)

> **Process boundary warning**: `libchdb` installs and modifies process-wide
> signal handlers during session initialization. Build and run `-tags chdb`
> **only in dedicated offline analysis processes**. Never load `libchdb` into a
> CUDA, SGLang, or GPU serving/training process.

### Pinned `libchdb` installation (no `curl | bash`)

Download the pinned release archive for your platform (`chdb` engine
`v26.11.2-rc.1`, source commit `59a7f688d1fc8d895115e104f09a2c4071490d6a`),
verify its SHA-256 checksum before unpacking, and point `CHDB_LIB_PATH` at the
verified shared library:

| Platform | Asset | SHA-256 |
| --- | --- | --- |
| `darwin-arm64` | `macos-arm64-libchdb-static.tar.gz` | `c60fa51f4e6d4538441ab9372b4c9b38d235af015d5bc3c40c896e7c79642b64` |
| `darwin-amd64` | `macos-x86_64-libchdb-static.tar.gz` | `c9c160467da5a1a63775d627de05fb20fd697a163f78f8bde518eed7d299b726` |
| `linux-amd64` | `linux-x86_64-libchdb-static-split.tar.gz` | `1843bd7e29dd79cc6acb6427099e9fff7793f433203f87bef6d249534cefe34b` |
| `linux-arm64` | `linux-aarch64-libchdb-static-split.tar.gz` | `16020252214e4c025e6375d2e7137565b5863052b275f94537599fe8089562ae` |

Example verification and run:

```sh
echo "<expected_sha256>  <asset.tar.gz>" | sha256sum -c -
tar -xzf <asset.tar.gz> -C /opt/chdb
CHDB_LIB_PATH=/opt/chdb/libchdb.so go run -tags chdb .
```

## Security policy

- Server binds to loopback (`127.0.0.1:8080`) by default and sets
  `X-Content-Type-Options: nosniff`.
- `/api/query` allows only single-statement `SELECT`, `DESCRIBE`, and
  `EXPLAIN ESTIMATE` against the session database (`tracedb`).
- External table functions (`file()`, `url()`, `s3()`, `remote()`, `hdfs()`,
  `mysql()`, `postgresql()`, `jdbc()`, `odbc()`), mutating/admin keywords
  (`INSERT`, `CREATE`, `DROP`, `ALTER`, `SET`, `SYSTEM`, `ATTACH`, `DETACH`,
  `KILL`), multi-statement `;`, and cross-database references are rejected.
- `int64` and `uint64` values with magnitude greater than `2^53`
  (`9007199254740992`) are encoded as JSON strings.

## Sample SQL queries

```sql
-- Top GPU trace spans by duration
SELECT SpanName, ServiceName, Duration, event_id
FROM otel_traces
ORDER BY Duration DESC
LIMIT 10

-- NCCL collective overhead
SELECT SpanName, Duration, event_id
FROM otel_traces
WHERE SpanName LIKE 'nccl.%'
ORDER BY Duration DESC

-- Telemetry-review receipt provenance (6x SHA-256 + wall/mono timings)
SELECT run_id, generation_id, eligible, sample_count,
       binary_sha256, trace_sha256, stage_wall_start_ns
FROM receipts

-- Inspect table schema or estimated scan size
DESCRIBE otel_traces
EXPLAIN ESTIMATE SELECT * FROM otel_traces
```
