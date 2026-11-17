# Inspector fixtures

The three `.json` files are the literal collective, dump-statistics and verbose
examples from NVIDIA NCCL `plugins/profiler/inspector/README.md`, commit
`12df1a11afad322be5a204a2db890161cbf8131d` (NCCL 2.32.3).
README SHA256: `505fd2905cd8f16597214971f2eb69396500b8c1a8f92c924e58c9e4a14a35f6`.
The `.jsonl` counterparts compact whitespace only and append newline framing;
keys and values are unchanged. These are documentation excerpts, not complete
captures and not measurements made here. In particular the statistics example
reports dropped records, which the parser preserves.

Source: https://github.com/NVIDIA/nccl/blob/12df1a11afad322be5a204a2db890161cbf8131d/plugins/profiler/inspector/README.md

The point-to-point test record is explicitly constructed using the real
`inspector_json.cc` fields, not presented as an upstream or native fixture.
The reader supports format v4.1 only, preserving raw unknown fields and separate
communicator/rank/collective/P2P sequence domains. It does not certify a complete
session or reconcile ring-buffer statistics against these excerpts.
NVIDIA's source license is retained in LICENSE.txt.

## Full communicator hashes

At the pinned NCCL revision above, `NCCL_COMM_HASH_LENGTH` is 17. A complete
64-bit hexadecimal hash needs 19 bytes: `0x`, 16 digits, and a terminator.
The producer can truncate the last byte; the native RAS/Inspector test rejects
that identity mismatch.

`inspector-full-comm-hash.patch` is byte-identical to the independently
reviewed producer repair. It changes the buffer to 19 bytes, formats the hash
with `PRIx64`, returns `inspectorBadHash` when `snprintf` fails or would
truncate, and propagates that result from `inspectorFillCommInfo` with
`INS_CHK`. Apply it only to the pinned source before building Inspector.
Keep the patch and resulting plugin SHA256 with qualification receipts; the
embedded Git revision alone does not identify a patched plugin. The reader and
diagnostic identity checks are unchanged. `TestProducerPatchPin` checks the
patch against the line below.

Patch SHA256: `c825c908d737876e370fbdbc0edef6ee6270370388ec34b6dc0aa3016233563e`

Review of the patch accepted source and CPU behavior only (a formatter
extracted from the patched and unpatched sources; no plugin build):
`~/tmp/lib-wt-next/20261010-full-testing-readiness/independent-nccl-producer-review/GRADE.md`
(SHA256 `d29e8164965d9c08f7c9fb3dfd91f6ccbbf2e6eb9587085515aa72705e9b23b7`).

One plugin has been built from this patch and pinned commit, on a Linux
aarch64 host (GB10), with CUDA 13.4 and `make -j2` in
`plugins/profiler/inspector`. It is 232232 bytes with SHA256
`e41cb2f3749b0d60b0fd39ec94bcf03fbc7893492de5403b62748794bea4ac3a`: an AArch64
ELF shared object exporting `ncclProfiler_v5`, needing `libcudart.so.13` and
`GLIBC_2.38`. Review accepted that compile and link only:
`~/tmp/lib-wt-next/20261010-full-testing-readiness/independent-nccl-target-build/GRADE.md`
(SHA256 `1e5dd5659cc149077077d638e82a55f2ba8df6b78b8fcc1da3526695da0aa30f`).
Plugin loading, dependency resolution and native RAS/Inspector identity parity
have not been observed. No x86_64 plugin has been built or reviewed; an x86_64
host needs its own build, pins and review.

## OTLP fixtures

`otlp/verbose.json`, `otlp/aggregated.json` and their `.headers` files are
the HTTP requests sent by NVIDIA NCCL v2.31.2-1's own Inspector OTLP exporter.
They were not written by hand or by this package.

Source, at tag `v2.31.2-1` (`makefiles/version.mk` 2.31.2, PKG_REVISION 1):

	c721b53047c6089e086f7138587a37c015d345a27c5b584342af5e8e7ca795e2  plugins/profiler/inspector/inspector_otel.cc
	c2b3a07ae08550de0017dab0b627d61c69fe0efb8d972b869e4ac8d558c8a2c8  plugins/profiler/inspector/inspector_otel.h
	32b453e795c9c0c5006ca4e980509b47b71acabad4c447cf1c7ce34cf264ed84  plugins/profiler/inspector/inspector_ring.cc
	07b6f37f762070898875d08231b37e63011a55155ea15391c722201ce9d04163  plugins/profiler/inspector/inspector.h
	1ec520d1bd970e9f487cc96a35d53765c46e3c8b808f03601b5f948d1de423ea  plugins/profiler/inspector/inspector.cc
	093aa24a8fbee1f41a75517114b0c5f647aaafb77fc087d9f489eeba93184e1b  plugins/profiler/inspector/README.md

`otlp/fixture.cc` `#include`s the unmodified `inspector_otel.cc` and links
the unmodified `inspector_ring.cc`. It stubs only the logger, the clock
(`inspectorGetTime`), the host name (`gethostname`, as `fixture-node`),
`ncclFuncToString` (copied from `inspector.cc`) and the rwlock wrappers. It
builds a two-comm list (ranks 0 and 1 of one communicator on GPU0 and GPU1),
enqueues three AllReduce completions per rank, one Send on rank 0 and one
Recv on rank 1 into the real completed rings, points
`OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` at a loopback listener with no path,
and calls `inspectorOtelCommInfoListDump`. The exporter drains the rings,
aggregates (or, verbose, emits per-operation points), encodes the body,
appends `/v1/metrics` and POSTs it; the listener saves the request. The only
edit to the capture is the ephemeral port in `Host:`, replaced by `PORT`.
The comm name contains a quote and a tab to exercise the exporter's escaping.

Build and run, from a checkout of the source above:

	I=nccl/plugins/profiler/inspector
	clang++ -std=c++17 -O1 -I$I -I$I/nccl -o fixture testdata/otlp/fixture.cc $I/inspector_ring.cc -lpthread
	./fixture verbose testdata/otlp/verbose
	./fixture aggregated testdata/otlp/aggregated

Output SHA256 (Apple clang, darwin/arm64), checked by `TestOTLPFixturePin`:

	3767dd3bdfc392af266731a76a365ce04a2f0674b81fde6423d6a81de953e23c  otlp/verbose.json
	6c6eb36c482c1f0f002fb3821cc42f8e802541afb46c598a88cac3425841650a  otlp/verbose.headers
	4875e9607eaa318076899c4a3e70285a9f168dddec8e06bee8bc2459b35932ec  otlp/aggregated.json
	757eb2bf612a034919151ad286730e6419062a0293c8c888ccd92ea29210b64a  otlp/aggregated.headers

What the source and capture establish:

- The body is OTLP/HTTP JSON (`ExportMetricsServiceRequest`), sent with
  `Content-Type: application/json` and `Connection: close` to plain `http://`.
  There is no protobuf or gzip path; the Inspector README says the encoding
  is not configurable.
- Every metric is a gauge; every point has a string `timeUnixNano`, a JSON
  number `asDouble` (finite, `setprecision(17)`) and string attributes.
- Verbose points carry `comm_id`, `coll_sn`/`p2p_sn`, exact sizes and
  `p2p_peer`, format `v5.2`. Aggregated points carry `message_size` buckets,
  no `comm_id`, format `v5.1`, and no operation count.
- No attribute names the rank. Ranks differ only in `gpu` (`GPU<ordinal>`).
- `comm_id` is `commHashStr`, formatted into a 17-byte buffer, so a hash with
  16 significant hex digits loses its last two: `0x1234abcd5678ef90` is sent
  as `0x1234abcd5678ef` (see Full communicator hashes above).
- The exporter reads only the response status line and never retries.
- `inspectorStateDump` runs the OTLP exporter instead of the JSON writer when
  `NCCL_INSPECTOR_OTEL_EXPORT=1`, and the OTLP exporter drains only live
  communicators: completions after the last dump of a destroyed communicator
  are discarded.

## RAS fixture

`status.json` is the literal NCCL 2.29.1 JSON example from NVIDIA NCCL's
`docs/userguide/source/troubleshooting/ras.rst`, commit
`12df1a11afad322be5a204a2db890161cbf8131d` (repository version 2.32.3).
Only documentation indentation was removed, a final newline retained, and the
rank host address replaced with the RFC 5737 documentation address
198.51.100.1.
It contains one responding rank and one unresponsive rank; it is documentation,
not an observation from this host. Source SHA256:
`5c8863d41777cc395ca30d79d5614939384752417ed52c76af9ff47e16d717d2`.

Source: https://github.com/NVIDIA/nccl/blob/12df1a11afad322be5a204a2db890161cbf8131d/docs/userguide/source/troubleshooting/ras.rst

`status-2.32.3.json` is constructed, not captured. It was rendered by
transcribing the `rasOutAppend` format strings of `jsonWriteHeader`,
`jsonStartCommunicator`, `jsonWriteRankData`, `jsonStartMissingRanks`,
`jsonWriteMissingRank`, `jsonEndCommunicator` and `jsonWriteFooter` in
`src/ras/client_support.cc` (lines 2116-2213, called from
`rasDumpCommsToJSON` at 2292-2363) at the same commit, which is tag
`v2.32.3-1`. The version string is `NCCL_MAJOR.NCCL_MINOR.NCCL_PATCH` with an
empty suffix from `makefiles/version.mk`, and the five `collective_counts`
keys are `ncclFuncToString` of `ncclFunc_t` 0 through `NCCL_NUM_FUNCTIONS`-1
(`src/include/nccl_common.h`, `src/collectives.cc`). All hashes, hosts, PIDs,
devices, counts, the timestamp and the collection time are invented. It shows
the emitter's layout, including an empty `missing_ranks` array; it is not
evidence that a running 2.32.3 job produces this response. Source SHA256s:
`client_support.cc` `b97f36cef1864940bd7eecd32ebfdf1053841fe85c6cb21fa3e60e1fc935a376`,
`version.mk` `87f07999de3fd29c5b1829d698036082e4cdc6eb16fba6449276af2677d1c8be`,
`nccl_common.h` `f5c19dc634ebfdfdc735a19ef3ef21363eb5f3ff8d238ee6c349b7e7baabfc86`.
Fixture SHA256: `61880717da37499e5e206f31cc60d78225ef5b7b5bc6e2148db4e79e61506a42`.

The same emitter writes `"host": "unknown"` and `"pid": -1` for a rank whose
RAS peer it cannot resolve. Read refuses such a rank as an invalid identity;
neither fixture contains one.

The client implements protocol 2 from `src/ras/client.cc` and
`src/ras/ras_internal.h` at the same revision: CLIENT PROTOCOL, TIMEOUT,
SET FORMAT json, STATUS, then EOF. Other JSON version schemas are explicitly
unsupported. Unknown JSON fields remain in Raw. The separate experimental
2.24.3 text profile is described in legacy-2.24.3.md; its fixture is constructed
from the producer source and does not satisfy authentic capture validation.
NVIDIA's source license is retained in LICENSE.txt.
