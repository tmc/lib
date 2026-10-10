# Managed interchange

`ReadExposition` accepts bounded Prometheus 0.0.4 and OpenMetrics 1.0.0 snapshots.
`ReadManaged` applies caller-selected mappings to canonical readings. Serialize
the result with the existing `Writer`; replay it with `ReadStreamStrict`.
Histogram components remain separate samples for a consumer to validate;
summaries, exemplars and unsupported metric types are refused. Metadata must
precede samples. Unknown fields are ignored by the managed mapping.

The additive `source` object uses `nvtelemetry.managed.v1`. It preserves exact
numeric text, producer version, field name, selected labels, native lineage and
the original publication timestamp spelling/unit. `SourceID` identifies the
source incarnation; `NativeOrigin` identifies the shared upstream observation
path. Calling two importers does not establish independent sensor evidence.

Each source also stores the full `ManagedField` conversion and its SHA-256
digest (Go JSON encoding of that field). Strict replay checks the digest,
canonical name/unit and exact scaled integer or float value against raw text.
Integer copies retain the canonical rounded float alongside exact `IntValue`.
Readers must explicitly select one source before joining duplicate lineage.

An exposition timestamp is not a sensor timestamp. The importer never sets
`HasSourceTimestamp`. Caller-provided query bounds refer to the collector's
clock; no wall-to-monotonic calibration is inferred. Freshness policies produce
unavailable readings when timestamps are absent or outside their configured
limits. Missing metrics remain absent. Counter reset detection belongs to the
existing canonical window consumer; the stateless importer does not infer a
counter epoch from its first snapshot.

Default retained labels are GPU identity fields only. Additional labels require
an explicit bounded allowlist. Do not select secrets, request IDs or environment
values. Exporters copy only the device UUID, never arbitrary source labels.

`DCGMExporterFields` pins the default counter mappings at NVIDIA exporter
[fafd151148052628061a80450b4ee037a5fa0c3c](https://github.com/NVIDIA/dcgm-exporter/blob/fafd151148052628061a80450b4ee037a5fa0c3c/etc/default-counters.csv).
It converts watts to milliwatts and MiB to bytes, retaining exact integer energy
counters. Record the actual deployed producer version separately. This mapping
does not prove that an exporter or DCGM session ran. DCGM blank sentinel ranges
are unavailable rather than valid numeric observations.

`WriteExposition` emits private canonical-unit names and separate availability
gauges. `WriteOTLPMetrics` emits OTLP/HTTP JSON private `nvtelemetry.*` names,
UCUM units and integer strings. Cumulative counters require an explicit known
counter start epoch. Unsigned integers above the signed OTLP range are refused;
bitmasks, events and unavailable readings require the diagnostic stream instead.
No sensor time or hardware semantic-convention stability is asserted.

Protocol references:
[Prometheus text](https://prometheus.io/docs/instrumenting/exposition_formats/),
[OpenMetrics 1.0.0](https://github.com/OpenObservability/OpenMetrics/blob/v1.0.0/specification/OpenMetrics.md),
[OTLP 1.11.0](https://opentelemetry.io/docs/specs/otlp/),
[GPU conventions (Development)](https://opentelemetry.io/docs/specs/semconv/hardware/gpu/).

## Qualification matrix

| Target | Implemented path | Remaining acceptance |
| --- | --- | --- |
| Direct NVML | Existing native sampler, unchanged | Independent exact-head physical comparison, dynamic MIG, overhead |
| Direct DCGM | Existing native helpers, unchanged | Admitted session ownership, field/status fixture comparison |
| DCGM exporter | Explicit pinned mappings and bounded offline import | Authentic deployed-version capture and direct/import comparison |
| Prometheus/OpenMetrics | Offline reader and exposition writer | Independent real local server scrape/query receipt |
| OTLP HTTP JSON | Metric request encoding and bounded delivery | Independent real collector receiver/backend query receipt |
| Datadog | Explicit configured OTLP endpoint, subject to provider support | Authenticated versioned receiver and query receipt |
| Grafana Cloud | Explicit configured OTLP endpoint | Authenticated receiver and query receipt |
| SigNoz | Explicit configured OTLP endpoint | Versioned receiver and query receipt |
| Elastic | Explicit configured OTLP endpoint, subject to provider support | Authenticated receiver and query receipt |
| New Relic | Explicit configured OTLP endpoint, subject to provider support | Authenticated receiver and query receipt |

Local byte fixtures and HTTP wire tests qualify their protocol behavior only.
Provider SDKs, network acquisition, native watch ownership and deployment stay
with existing consumers; no new dependencies or duplicate collector are added.
