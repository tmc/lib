package obsotlp

import "github.com/tmc/lib/nvidia/x/host/otlp"

// ExportStats describes spans and distinct attribute values in one export.
type ExportStats = otlp.ExportStats

// InspectExport inventories spans and validates the registered vocabulary.
func InspectExport(spans []Span) (ExportStats, error) {
	return otlp.InspectExport(spans)
}
