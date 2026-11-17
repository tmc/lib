package obsotlp

import (
	"io"

	"github.com/tmc/lib/nvidia/x/host/otlp"
)

// ReadTracesJSON reads OTLP/JSON ExportTraceServiceRequest documents from r,
// such as the output of [WriteTracesJSON] or an OpenTelemetry Collector file
// exporter (one document per line), and returns their spans in input order.
func ReadTracesJSON(r io.Reader) ([]Span, error) {
	return otlp.ReadTracesJSON(r)
}
