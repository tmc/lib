package telemetry

import (
	"fmt"
	"io"
	"strings"
)

// DDMetricMapping describes a Datadog source metric and its OTLP projection.
// Sum entries describe cumulative monotonic counters. Names under hw.gpu
// include GPU-specific extensions where no standard instrument exists.
type DDMetricMapping struct {
	Datadog, OTLP, Unit, Type string
	// Conversion describes required derivation or scaling before export.
	Conversion string
}

// DDMetricMappings lists projections from the Datadog Agent GPU metric spec.
// A trailing .* selects a family of input series for a derived metric.
var DDMetricMappings = []DDMetricMapping{
	{"gpu.sm_utilization", "hw.gpu.utilization", "1", "gauge", "percent × 0.01"},
	{"gpu.sm_active", "hw.gpu.sm.active", "1", "gauge", "percent × 0.01"},
	{"gpu.sm_occupancy", "hw.gpu.sm.occupancy", "1", "gauge", "percent × 0.01"},
	{"gpu.tensor_active", "hw.gpu.pipe.utilization", "1", "gauge", "percent × 0.01, pipe=tensor"},
	{"gpu.dram_active", "hw.gpu.memory.bandwidth.utilization", "1", "gauge", "percent × 0.01"},
	{"gpu.clock.speed.sm", "hw.gpu.clock.frequency", "MHz", "gauge", ""},
	{"gpu.clock.speed.sm.max", "hw.gpu.clock.frequency.max", "MHz", "gauge", ""},
	{"gpu.clock.throttled_while_active", "hw.gpu.clock.throttle", "1", "gauge", ""},
	{"gpu.clock.throttle_reasons.*", "hw.gpu.clock.throttle.bitmask", "1", "gauge", "combine reason series using their NVML bit positions"},
	{"gpu.power.usage", "hw.power", "W", "gauge", "mW × 0.001"},
	{"gpu.power.management_limit", "hw.power.limit", "W", "gauge", "mW × 0.001"},
	{"gpu.total_energy_consumption", "hw.energy", "J", "sum", "mJ × 0.001"},
	{"gpu.temperature", "hw.temperature", "Cel", "gauge", ""},
	{"gpu.memory.free", "hw.gpu.memory.usage", "By", "updownsum", "memory.limit minus memory.free"},
	{"gpu.memory.limit", "hw.gpu.memory.limit", "By", "updownsum", ""},
	{"gpu.memory.bar1.used", "hw.gpu.memory.bar1.usage", "By", "gauge", ""},
	{"gpu.memory.bar1.total", "hw.gpu.memory.bar1.limit", "By", "gauge", ""},
	{"gpu.errors.xid.total", "hw.gpu.xid.errors", "{error}", "sum", "Agent observation epoch"},
	{"gpu.errors.ecc.uncorrected.total", "hw.errors", "{error}", "sum", ""},
	{"gpu.remapped_rows.correctable", "hw.gpu.memory.remapped_rows", "1", "gauge", ""},
	{"gpu.remapped_rows.failed", "hw.gpu.memory.remapped_rows.status", "1", "gauge", ""},
	{"gpu.ecc.repair_pending.channel", "hw.gpu.memory.repair.pending", "1", "gauge", ""},
	{"gpu.nvlink.throughput.raw.rx.total", "hw.gpu.nvlink.io", "By/s", "gauge", "receive rate, kBy/s × 1000"},
	{"gpu.nvlink.throughput.raw.tx.total", "hw.gpu.nvlink.io", "By/s", "gauge", "transmit rate, kBy/s × 1000"},
	{"gpu.nvlink.count.active", "hw.gpu.nvlink.links", "1", "gauge", ""},
	{"gpu.nvlink.errors.replay", "hw.gpu.nvlink.errors", "{error}", "sum", ""},
	{"gpu.nvlink.errors.symbol", "hw.gpu.nvlink.signal_errors", "{error}", "sum", ""},
	{"gpu.pci.throughput.rx", "hw.gpu.io", "By", "sum", "requires integration over measured intervals, receive"},
	{"gpu.pci.throughput.tx", "hw.gpu.io", "By", "sum", "requires integration over measured intervals, transmit"},
	{"gpu.pci.replay_counter", "hw.gpu.pcie.replays", "1", "sum", ""},
	{"gpu.pci.link.speed.current", "hw.gpu.pcie.link.generation", "1", "gauge", "requires link width and known speed-to-generation table"},
	{"gpu.pci.link.width.current", "hw.gpu.pcie.link.width", "1", "gauge", ""},
	{"gpu.pci.link.speed.degraded", "hw.gpu.pcie.link.degraded", "1", "gauge", ""},
	{"gpu.c2c.errors.interrupt", "hw.gpu.c2c.errors", "{error}", "sum", "error class=interrupt"},
	{"gpu.c2c.errors.replay", "hw.gpu.c2c.errors", "{error}", "sum", "error class=replay"},
	{"gpu.c2c.errors.replay.b2b", "hw.gpu.c2c.errors", "{error}", "sum", "error class=back-to-back replay"},
	{"gpu.process.sm_active", "hw.gpu.process.utilization", "1", "gauge", "percent × 0.01"},
	{"gpu.process.memory.usage", "hw.gpu.process.memory.usage", "By", "gauge", ""},
}

// FormatDDMappingMarkdown writes the mapping table as Markdown.
func FormatDDMappingMarkdown(w io.Writer) error {
	var b strings.Builder
	b.WriteString("| Datadog | OTLP | Unit | Type | Conversion |\n| --- | --- | --- | --- | --- |\n")
	for _, m := range DDMetricMappings {
		fmt.Fprintf(&b, "| `%s` | `%s` | `%s` | %s | %s |\n", m.Datadog, m.OTLP, m.Unit, m.Type, m.Conversion)
	}
	n, err := io.WriteString(w, b.String())
	if err == nil && n != b.Len() {
		return io.ErrShortWrite
	}
	return err
}
