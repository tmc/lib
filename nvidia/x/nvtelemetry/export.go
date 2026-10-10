package nvtelemetry

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"
	"unicode"
	"unicode/utf8"
)

// ExportOptions selects a bounded snapshot encoding. Metrics use private names
// nvtelemetry.*, not the developmental OpenTelemetry hardware conventions.
// CounterStartUnixNanos must be explicitly known for cumulative OTLP counters.
type ExportOptions struct {
	MaxReadings, MaxBytes int
	OpenMetrics           bool
	CounterStartUnixNanos int64
	HasCounterStart       bool
}

func exportLimits(o ExportOptions) (int, int, error) {
	n, b := o.MaxReadings, o.MaxBytes
	if n == 0 {
		n = 4096
	}
	if b == 0 {
		b = 1 << 20
	}
	if n < 1 || n > 65536 || b < 1 || b > 64<<20 {
		return 0, 0, fmt.Errorf("export: invalid limit")
	}
	return n, b, nil
}

func exportWrite(w io.Writer, data []byte, limit int) error {
	if w == nil {
		return fmt.Errorf("export: nil writer")
	}
	if len(data) > limit {
		return fmt.Errorf("export: byte limit")
	}
	n, e := w.Write(data)
	if e == nil && n != len(data) {
		e = io.ErrShortWrite
	}
	return e
}

func exportReading(r Reading) error {
	if !utf8.ValidString(r.DeviceUUID) {
		return fmt.Errorf("export: invalid utf-8 device identity")
	}
	for _, c := range r.DeviceUUID {
		if !unicode.IsPrint(c) {
			return fmt.Errorf("export: control character in device identity")
		}
	}
	if (r.Evidence == EvidenceUnavailable) != (r.UnavailableReason != "") {
		return fmt.Errorf("export: contradictory availability")
	}
	kind, _ := LookupMetricKind(r.Name)
	if kind == KindCounter && !r.IsInt && r.Value < 0 {
		return fmt.Errorf("export: negative cumulative counter")
	}
	return nil
}

// WriteExposition emits canonical-unit private metrics and explicit availability
// gauges. Raw source labels are never copied to exported metric labels.
func WriteExposition(w io.Writer, readings []Reading, o ExportOptions) error {
	n, b, e := exportLimits(o)
	if e != nil {
		return e
	}
	if len(readings) > n {
		return fmt.Errorf("export: reading limit")
	}
	var out bytes.Buffer
	seen := map[string]bool{}
	declared := map[string]bool{}
	for _, r := range readings {
		if e := exportReading(r); e != nil {
			return e
		}
		if r.Evidence != EvidenceMeasured && r.Evidence != EvidenceDerived && r.Evidence != EvidenceUnavailable {
			return fmt.Errorf("export: invalid evidence")
		}
		if !metricName(r.Name) || r.DeviceUUID == "" || len(r.DeviceUUID) > 256 {
			return fmt.Errorf("export: invalid identity")
		}
		u, ok := LookupMetricUnit(r.Name)
		if !ok || u != r.Unit {
			return fmt.Errorf("export: invalid unit")
		}
		key := r.Name + "/" + r.DeviceUUID
		if seen[key] {
			return fmt.Errorf("export: duplicate series")
		}
		seen[key] = true
		label := "{device_uuid=" + strconv.Quote(r.DeviceUUID) + "}"
		name := "nvtelemetry_" + r.Name
		kind, ok := LookupMetricKind(r.Name)
		if !ok || kind == KindBitmask || kind == KindEvent {
			return fmt.Errorf("export: unsupported metric kind")
		}
		family := name
		if kind == KindCounter {
			name += "_total"
			if !o.OpenMetrics {
				family = name
			}
		}
		if !declared[family] {
			fmt.Fprintf(&out, "# TYPE %s %s\n# TYPE %s_available gauge\n", family, kind, name)
			declared[family] = true
		}
		available := 0
		if r.IsAvailable() {
			available = 1
			if math.IsNaN(r.Value) || math.IsInf(r.Value, 0) {
				return fmt.Errorf("export: non-finite value")
			}
			value := strconv.FormatFloat(r.Value, 'g', -1, 64)
			if r.IsInt {
				value = strconv.FormatUint(r.IntValue, 10)
			}
			fmt.Fprintf(&out, "%s%s %s\n", name, label, value)
		}
		fmt.Fprintf(&out, "%s_available%s %d\n", name, label, available)
		if out.Len() > b {
			return fmt.Errorf("export: byte limit")
		}
	}
	if o.OpenMetrics {
		out.WriteString("# EOF\n")
	}
	return exportWrite(w, out.Bytes(), b)
}

// WriteOTLPMetrics writes an OTLP/HTTP JSON ExportMetricsServiceRequest. Gauges
// have no invented start time. Cumulative counters require an explicit epoch.
// Bitmasks/events and unavailable readings are refused, not miscast as gauges.
func WriteOTLPMetrics(w io.Writer, readings []Reading, o ExportOptions) error {
	n, b, e := exportLimits(o)
	if e != nil {
		return e
	}
	if len(readings) > n {
		return fmt.Errorf("export: reading limit")
	}
	metrics := make([]any, 0, len(readings))
	seen := map[string]bool{}
	for _, r := range readings {
		if e := exportReading(r); e != nil {
			return e
		}
		if r.Evidence != EvidenceMeasured && r.Evidence != EvidenceDerived {
			return fmt.Errorf("export: invalid or unavailable evidence")
		}
		if !r.IsAvailable() {
			return fmt.Errorf("export: unavailable reading requires diagnostic stream")
		}
		unit, ok := LookupMetricUnit(r.Name)
		if !ok || unit != r.Unit || r.TimestampUnix <= 0 || r.DeviceUUID == "" || len(r.DeviceUUID) > 256 {
			return fmt.Errorf("export: invalid identity, unit or timestamp")
		}
		key := r.Name + "/" + r.DeviceUUID
		if seen[key] {
			return fmt.Errorf("export: duplicate series")
		}
		seen[key] = true
		kind, ok := LookupMetricKind(r.Name)
		if !ok || kind == KindBitmask || kind == KindEvent {
			return fmt.Errorf("export: unsupported metric kind")
		}
		point := map[string]any{"timeUnixNano": strconv.FormatInt(r.TimestampUnix, 10), "attributes": []any{map[string]any{"key": "nvtelemetry.device.uuid", "value": map[string]string{"stringValue": r.DeviceUUID}}}}
		if r.IsInt {
			if r.IntValue > math.MaxInt64 {
				return fmt.Errorf("export: otlp signed integer overflow")
			}
			point["asInt"] = strconv.FormatUint(r.IntValue, 10)
		} else {
			if math.IsNaN(r.Value) || math.IsInf(r.Value, 0) {
				return fmt.Errorf("export: non-finite value")
			}
			point["asDouble"] = r.Value
		}
		ucum := map[string]string{"percent": "%", "bytes": "By", "bytes_per_sec": "By/s", "milliwatts": "mW", "millijoules": "mJ", "celsius": "Cel", "mhz": "MHz", "joules": "J"}[unit]
		if ucum == "" {
			return fmt.Errorf("export: unsupported unit")
		}
		metric := map[string]any{"name": "nvtelemetry." + r.Name, "unit": ucum}
		points := []any{point}
		if kind == KindCounter {
			if !o.HasCounterStart || o.CounterStartUnixNanos <= 0 || o.CounterStartUnixNanos > r.TimestampUnix {
				return fmt.Errorf("export: unknown counter epoch")
			}
			point["startTimeUnixNano"] = strconv.FormatInt(o.CounterStartUnixNanos, 10)
			metric["sum"] = map[string]any{"dataPoints": points, "aggregationTemporality": 2, "isMonotonic": true}
		} else {
			metric["gauge"] = map[string]any{"dataPoints": points}
		}
		metrics = append(metrics, metric)
	}
	data, e := json.Marshal(map[string]any{"resourceMetrics": []any{map[string]any{"scopeMetrics": []any{map[string]any{"scope": map[string]string{"name": "github.com/tmc/lib/nvidia/x/nvtelemetry"}, "metrics": metrics}}}}})
	if e != nil {
		return e
	}
	return exportWrite(w, data, b)
}
