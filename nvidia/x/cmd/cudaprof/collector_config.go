package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"reflect"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cuptiactivity"
)

// CollectorConfig is the single source of truth for file-based cudaprof
// collector configuration (-config, -validate-config, -export-default-config).
type CollectorConfig struct {
	Version           int                          `json:"version" yaml:"version"`
	Mode              string                       `json:"mode" yaml:"mode"`
	MaxBufferBytes    int64                        `json:"max_buffer_bytes" yaml:"max_buffer_bytes"`
	RingSlots         int                          `json:"ring_slots" yaml:"ring_slots"`
	DriverAPIFirewall []cuptiactivity.FirewallRule `json:"driver_api_firewall,omitempty" yaml:"cudaApiFirewallRules,omitempty"`
	Activity          ActivityCollectorConfig      `json:"activity" yaml:"activity"`
	PCSampling        PCSamplingCollectorConfig    `json:"pc_sampling" yaml:"pc_sampling"`
	PMCounter         PMCounterCollectorConfig     `json:"pm_counter" yaml:"pm_counter"`
	Limits            CollectorArtifactLimits      `json:"limits" yaml:"limits"`
}

// ActivityCollectorConfig bounds CUPTI activity collection and driver API filtering.
type ActivityCollectorConfig struct {
	BufferBytes       int                          `json:"buffer_bytes" yaml:"buffer_bytes"`
	MaxBufferBytes    int64                        `json:"max_buffer_bytes" yaml:"max_buffer_bytes"`
	MaxBuffers        int                          `json:"max_buffers" yaml:"max_buffers"`
	MaxRecords        int                          `json:"max_records" yaml:"max_records"`
	FlushIntervalMs   int                          `json:"flush_interval_ms" yaml:"flush_interval_ms"`
	TraceRuntimeAPI   bool                         `json:"trace_runtime_api" yaml:"trace_runtime_api"`
	TraceDriverAPI    bool                         `json:"trace_driver_api" yaml:"trace_driver_api"`
	GraphTrace        string                       `json:"graph_trace" yaml:"graph_trace"`
	Memsets           bool                         `json:"memsets" yaml:"memsets"`
	UnifiedMemory     bool                         `json:"unified_memory" yaml:"unified_memory"`
	MemoryPolicy      bool                         `json:"memory_policy" yaml:"memory_policy"`
	DriverAPIFirewall []cuptiactivity.FirewallRule `json:"driver_api_firewall" yaml:"driver_api_firewall"`
}

// PCSamplingCollectorConfig configures hardware program-counter sampling.
type PCSamplingCollectorConfig struct {
	Enabled bool `json:"enabled" yaml:"enabled"`
	Period  int  `json:"period" yaml:"period"`
}

// PMCounterCollectorConfig configures hardware PM-counter sampling parameters.
type PMCounterCollectorConfig struct {
	SampleRateHz           int   `json:"sample_rate_hz" yaml:"sample_rate_hz"`
	UpdateIntervalNsec     int64 `json:"update_interval_nsec" yaml:"update_interval_nsec"`
	ReadbackHoldoffNsec    int64 `json:"readback_holdoff_nsec" yaml:"readback_holdoff_nsec"`
	MaxHistoryDurationMsec int64 `json:"max_history_duration_msec" yaml:"max_history_duration_msec"`
	HardwareBufferBytes    int64 `json:"hardware_buffer_bytes" yaml:"hardware_buffer_bytes"`
	KeepLatest             bool  `json:"keep_latest" yaml:"keep_latest"`
}

// CollectorArtifactLimits bounds capture journal records and embedded file sizes.
type CollectorArtifactLimits struct {
	MaxJournalRecords int64 `json:"max_journal_records" yaml:"max_journal_records"`
	CaptureFileBytes  int64 `json:"capture_file_bytes" yaml:"capture_file_bytes"`
	CaptureTotalBytes int64 `json:"capture_total_bytes" yaml:"capture_total_bytes"`
}

// DefaultCollectorConfig returns the canonical default collector configuration.
func DefaultCollectorConfig() CollectorConfig {
	defFW := cuptiactivity.DefaultDriverAPIFirewall()
	return CollectorConfig{
		Version:        1,
		Mode:           "activity",
		MaxBufferBytes: 16 << 20,
		RingSlots:      4096,
		Activity: ActivityCollectorConfig{
			BufferBytes:       1 << 20,
			MaxBufferBytes:    16 << 20,
			MaxBuffers:        16,
			MaxRecords:        100000,
			FlushIntervalMs:   0,
			TraceRuntimeAPI:   true,
			TraceDriverAPI:    true,
			GraphTrace:        "node",
			Memsets:           false,
			UnifiedMemory:     false,
			MemoryPolicy:      false,
			DriverAPIFirewall: append([]cuptiactivity.FirewallRule(nil), defFW.Rules...),
		},
		PCSampling: PCSamplingCollectorConfig{
			Enabled: false,
			Period:  0,
		},
		PMCounter: PMCounterCollectorConfig{
			SampleRateHz:           10000,
			UpdateIntervalNsec:     100_000_000,
			ReadbackHoldoffNsec:    100_000,
			MaxHistoryDurationMsec: 1000,
			HardwareBufferBytes:    512 << 10,
			KeepLatest:             true,
		},
		Limits: CollectorArtifactLimits{
			MaxJournalRecords: 1_000_000,
			CaptureFileBytes:  captureFileBytes,
			CaptureTotalBytes: captureTotalBytes,
		},
	}
}

var validCollectorModes = map[string]bool{
	"activity":       true,
	"pcsampling":     true,
	"range":          true,
	"pmsampling":     true,
	"flightrecorder": true,
}

// Validate checks memory budgets, ring sizes, collector modes, and driver API
// firewall rules in c.
func (c CollectorConfig) Validate() error {
	if c.Version != 1 {
		return fmt.Errorf("invalid config version %d (want 1)", c.Version)
	}
	if !validCollectorModes[c.Mode] {
		return fmt.Errorf("invalid collector mode %q (want activity, pcsampling, range, pmsampling, or flightrecorder)", c.Mode)
	}
	if c.MaxBufferBytes <= 0 || c.MaxBufferBytes%8 != 0 {
		return fmt.Errorf("invalid max_buffer_bytes %d (must be a positive multiple of 8)", c.MaxBufferBytes)
	}
	if c.RingSlots <= 0 {
		return fmt.Errorf("invalid ring_slots %d (must be positive)", c.RingSlots)
	}
	if c.Activity.BufferBytes <= 0 || c.Activity.BufferBytes%8 != 0 {
		return fmt.Errorf("invalid activity.buffer_bytes %d (must be a positive multiple of 8)", c.Activity.BufferBytes)
	}
	if c.Activity.MaxBufferBytes <= 0 || c.Activity.MaxBufferBytes%8 != 0 {
		return fmt.Errorf("invalid activity.max_buffer_bytes %d (must be a positive multiple of 8)", c.Activity.MaxBufferBytes)
	}
	if c.Activity.MaxBufferBytes < int64(c.Activity.BufferBytes) {
		return fmt.Errorf("invalid activity.max_buffer_bytes %d (must be >= activity.buffer_bytes %d)", c.Activity.MaxBufferBytes, c.Activity.BufferBytes)
	}
	if c.Activity.MaxBuffers <= 0 {
		return fmt.Errorf("invalid activity.max_buffers %d (must be positive)", c.Activity.MaxBuffers)
	}
	if c.Activity.MaxRecords <= 0 {
		return fmt.Errorf("invalid activity.max_records %d (must be positive)", c.Activity.MaxRecords)
	}
	if c.Activity.FlushIntervalMs < 0 {
		return fmt.Errorf("invalid activity.flush_interval_ms %d (must be non-negative)", c.Activity.FlushIntervalMs)
	}
	if c.Activity.GraphTrace != "" && c.Activity.GraphTrace != "node" && c.Activity.GraphTrace != "envelope" {
		return fmt.Errorf("invalid activity.graph_trace %q (want node or envelope)", c.Activity.GraphTrace)
	}

	rules := c.Activity.DriverAPIFirewall
	if len(c.DriverAPIFirewall) > 0 {
		rules = append(append([]cuptiactivity.FirewallRule(nil), c.DriverAPIFirewall...), rules...)
	}
	fw := &cuptiactivity.DriverAPIFirewall{Rules: rules}
	if err := fw.Validate(); err != nil {
		return err
	}
	if err := fw.CheckLaunchCoverage(); err != nil {
		return err
	}

	if c.PCSampling.Period < 0 || (c.PCSampling.Period != 0 && (c.PCSampling.Period < 5 || c.PCSampling.Period > 31)) {
		return fmt.Errorf("invalid pc_sampling.period %d (must be 0 or 5..31)", c.PCSampling.Period)
	}
	if c.PMCounter.SampleRateHz <= 0 {
		return fmt.Errorf("invalid pm_counter.sample_rate_hz %d (must be positive)", c.PMCounter.SampleRateHz)
	}
	if c.PMCounter.UpdateIntervalNsec <= 0 {
		return fmt.Errorf("invalid pm_counter.update_interval_nsec %d (must be positive)", c.PMCounter.UpdateIntervalNsec)
	}
	if c.PMCounter.ReadbackHoldoffNsec < 0 {
		return fmt.Errorf("invalid pm_counter.readback_holdoff_nsec %d (must be non-negative)", c.PMCounter.ReadbackHoldoffNsec)
	}
	if c.PMCounter.MaxHistoryDurationMsec < 0 {
		return fmt.Errorf("invalid pm_counter.max_history_duration_msec %d (must be non-negative)", c.PMCounter.MaxHistoryDurationMsec)
	}
	if c.PMCounter.HardwareBufferBytes <= 0 {
		return fmt.Errorf("invalid pm_counter.hardware_buffer_bytes %d (must be positive)", c.PMCounter.HardwareBufferBytes)
	}
	if c.Limits.MaxJournalRecords <= 0 {
		return fmt.Errorf("invalid limits.max_journal_records %d (must be positive)", c.Limits.MaxJournalRecords)
	}
	if c.Limits.CaptureFileBytes <= 0 {
		return fmt.Errorf("invalid limits.capture_file_bytes %d (must be positive)", c.Limits.CaptureFileBytes)
	}
	if c.Limits.CaptureTotalBytes < c.Limits.CaptureFileBytes {
		return fmt.Errorf("invalid limits.capture_total_bytes %d (must be >= limits.capture_file_bytes %d)", c.Limits.CaptureTotalBytes, c.Limits.CaptureFileBytes)
	}
	return nil
}

// applyToCaptureOptions copies validated CollectorConfig settings onto o.
func (c CollectorConfig) applyToCaptureOptions(o *captureOptions) {
	o.APIActivity = c.Activity.TraceRuntimeAPI || c.Activity.TraceDriverAPI
	o.apiActivitySet = true
	o.Memsets = c.Activity.Memsets
	o.UnifiedMemory = c.Activity.UnifiedMemory
	o.MemoryPolicy = c.Activity.MemoryPolicy
	if c.Activity.GraphTrace != "" {
		o.GraphTrace = graphTraceMode(c.Activity.GraphTrace)
	}
	if c.Activity.FlushIntervalMs > 0 {
		o.FlushInterval = time.Duration(c.Activity.FlushIntervalMs) * time.Millisecond
	}
	rules := c.Activity.DriverAPIFirewall
	if len(c.DriverAPIFirewall) > 0 {
		rules = append(append([]cuptiactivity.FirewallRule(nil), c.DriverAPIFirewall...), rules...)
	}
	if len(rules) > 0 {
		o.APIFirewall = &cuptiactivity.DriverAPIFirewall{Rules: rules}
	}
	if c.Mode == "pcsampling" || c.PCSampling.Enabled {
		o.PCSampling = true
	}
	if c.PCSampling.Period > 0 {
		o.PCSamplingPeriod = c.PCSampling.Period
	}
	if c.Limits.MaxJournalRecords > 0 {
		o.MaxJournalRecords = c.Limits.MaxJournalRecords
	}
	if c.Limits.CaptureFileBytes > 0 {
		o.CaptureFileBytes = c.Limits.CaptureFileBytes
	}
	if c.Limits.CaptureTotalBytes > 0 {
		o.CaptureTotalBytes = c.Limits.CaptureTotalBytes
	}
}

// FormatCollectorConfigJSON serializes cfg as indented JSON.
func FormatCollectorConfigJSON(cfg CollectorConfig) ([]byte, error) {
	b, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

// FormatCollectorConfigYAML serializes cfg as a deterministic YAML subset
// derived directly from the CollectorConfig struct fields and tags.
func FormatCollectorConfigYAML(cfg CollectorConfig) ([]byte, error) {
	var b bytes.Buffer
	b.WriteString("# cudaprof collector configuration\n")
	if err := writeStructYAML(&b, reflect.ValueOf(cfg), 0); err != nil {
		return nil, err
	}
	return b.Bytes(), nil
}

func primaryTagName(f reflect.StructField) (string, bool) {
	tag := f.Tag.Get("json")
	if tag == "" {
		tag = f.Tag.Get("yaml")
	}
	if tag == "" || tag == "-" {
		return "", false
	}
	parts := strings.Split(tag, ",")
	omitEmpty := false
	for _, p := range parts[1:] {
		if p == "omitempty" {
			omitEmpty = true
		}
	}
	return parts[0], omitEmpty
}

func writeStructYAML(b *bytes.Buffer, v reflect.Value, indent int) error {
	t := v.Type()
	prefix := strings.Repeat("  ", indent)
	for i := 0; i < t.NumField(); i++ {
		sf := t.Field(i)
		if !sf.IsExported() {
			continue
		}
		name, omitEmpty := primaryTagName(sf)
		if name == "" {
			continue
		}
		fv := v.Field(i)
		if omitEmpty && fv.IsZero() {
			continue
		}
		switch fv.Kind() {
		case reflect.Struct:
			fmt.Fprintf(b, "%s%s:\n", prefix, name)
			if err := writeStructYAML(b, fv, indent+1); err != nil {
				return err
			}
		case reflect.Slice:
			if fv.Len() == 0 {
				fmt.Fprintf(b, "%s%s: []\n", prefix, name)
				continue
			}
			elemKind := fv.Type().Elem().Kind()
			if elemKind == reflect.Struct {
				fmt.Fprintf(b, "%s%s:\n", prefix, name)
				for j := 0; j < fv.Len(); j++ {
					writeSliceStructItemYAML(b, fv.Index(j), indent+1)
				}
			} else {
				fmt.Fprintf(b, "%s%s: %s\n", prefix, name, formatStringSliceYAML(fv))
			}
		case reflect.String:
			fmt.Fprintf(b, "%s%s: %s\n", prefix, name, formatScalarStringYAML(fv.String()))
		case reflect.Bool:
			fmt.Fprintf(b, "%s%s: %t\n", prefix, name, fv.Bool())
		case reflect.Int, reflect.Int64:
			fmt.Fprintf(b, "%s%s: %d\n", prefix, name, fv.Int())
		default:
			return fmt.Errorf("unsupported YAML field kind %s", fv.Kind())
		}
	}
	return nil
}

func writeSliceStructItemYAML(b *bytes.Buffer, v reflect.Value, indent int) {
	t := v.Type()
	prefix := strings.Repeat("  ", indent)
	first := true
	for i := 0; i < t.NumField(); i++ {
		sf := t.Field(i)
		if !sf.IsExported() {
			continue
		}
		name, omitEmpty := primaryTagName(sf)
		if name == "" {
			continue
		}
		fv := v.Field(i)
		if omitEmpty && fv.IsZero() {
			continue
		}
		linePrefix := prefix + "  "
		if first {
			linePrefix = prefix + "- "
			first = false
		}
		switch fv.Kind() {
		case reflect.String:
			fmt.Fprintf(b, "%s%s: %s\n", linePrefix, name, formatScalarStringYAML(fv.String()))
		case reflect.Slice:
			fmt.Fprintf(b, "%s%s: %s\n", linePrefix, name, formatStringSliceYAML(fv))
		}
	}
}

func formatStringSliceYAML(v reflect.Value) string {
	parts := make([]string, v.Len())
	for i := 0; i < v.Len(); i++ {
		parts[i] = formatScalarStringYAML(v.Index(i).String())
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

func formatScalarStringYAML(s string) string {
	if s == "" || strings.ContainsAny(s, "*?[]:#,{}&!|>%'\"`@ \t") {
		return strconv.Quote(s)
	}
	return s
}

// ParseCollectorConfig parses a JSON or YAML-subset collector configuration,
// starting from DefaultCollectorConfig() so partial configs inherit safe
// defaults while any unknown field or invalid value fails strictly.
func ParseCollectorConfig(data []byte) (CollectorConfig, error) {
	cfg := DefaultCollectorConfig()
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return CollectorConfig{}, errors.New("collector config is empty")
	}
	if trimmed[0] == '{' {
		dec := json.NewDecoder(bytes.NewReader(trimmed))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&cfg); err != nil {
			return CollectorConfig{}, fmt.Errorf("parse collector config JSON: %w", err)
		}
		var trailing any
		if err := dec.Decode(&trailing); err != io.EOF {
			return CollectorConfig{}, errors.New("parse collector config JSON: unexpected trailing data")
		}
		return cfg, nil
	}
	if err := parseYAMLSubsetInto(string(data), &cfg); err != nil {
		return CollectorConfig{}, fmt.Errorf("parse collector config YAML: %w", err)
	}
	return cfg, nil
}

// LoadCollectorConfig reads, parses, and validates a collector config file.
func LoadCollectorConfig(path string) (CollectorConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return CollectorConfig{}, fmt.Errorf("read collector config %s: %w", path, err)
	}
	cfg, err := ParseCollectorConfig(data)
	if err != nil {
		return CollectorConfig{}, err
	}
	if err := cfg.Validate(); err != nil {
		return CollectorConfig{}, err
	}
	return cfg, nil
}

type yamlLine struct {
	lineNo int
	indent int
	text   string
}

func parseYAMLSubsetInto(input string, cfg *CollectorConfig) error {
	rawLines := strings.Split(input, "\n")
	var lines []yamlLine
	for idx, raw := range rawLines {
		cleaned := stripYAMLComment(raw)
		trimmed := strings.TrimSpace(cleaned)
		if trimmed == "" || trimmed == "---" || trimmed == "..." {
			continue
		}
		indent := len(cleaned) - len(strings.TrimLeft(cleaned, " "))
		if strings.Contains(cleaned[:indent], "\t") {
			return fmt.Errorf("line %d: tabs are not allowed for YAML indentation", idx+1)
		}
		lines = append(lines, yamlLine{lineNo: idx + 1, indent: indent, text: trimmed})
	}
	if len(lines) == 0 {
		return errors.New("empty YAML document")
	}
	next, err := parseYAMLStruct(lines, 0, lines[0].indent, reflect.ValueOf(cfg).Elem())
	if err != nil {
		return err
	}
	if next != len(lines) {
		return fmt.Errorf("line %d: unexpected indentation or trailing content %q", lines[next].lineNo, lines[next].text)
	}
	return nil
}

func stripYAMLComment(s string) string {
	inSingle := false
	inDouble := false
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\'':
			if !inDouble {
				inSingle = !inSingle
			}
		case '"':
			if !inSingle && (i == 0 || s[i-1] != '\\') {
				inDouble = !inDouble
			}
		case '#':
			if !inSingle && !inDouble && (i == 0 || s[i-1] == ' ' || s[i-1] == '\t') {
				return s[:i]
			}
		}
	}
	return s
}

func lookupStructFieldByKey(v reflect.Value, key string) (reflect.Value, bool) {
	t := v.Type()
	for i := 0; i < t.NumField(); i++ {
		sf := t.Field(i)
		if !sf.IsExported() {
			continue
		}
		for _, tagKey := range []string{"json", "yaml"} {
			if tag := sf.Tag.Get(tagKey); tag != "" && tag != "-" {
				name := strings.Split(tag, ",")[0]
				if name == key {
					return v.Field(i), true
				}
			}
		}
	}
	return reflect.Value{}, false
}

func parseYAMLStruct(lines []yamlLine, start, baseIndent int, target reflect.Value) (int, error) {
	seen := make(map[string]bool)
	i := start
	for i < len(lines) {
		ln := lines[i]
		if ln.indent < baseIndent {
			return i, nil
		}
		if ln.indent > baseIndent {
			return i, fmt.Errorf("line %d: unexpected indentation (%d > %d) at %q", ln.lineNo, ln.indent, baseIndent, ln.text)
		}
		if strings.HasPrefix(ln.text, "- ") || ln.text == "-" {
			return i, nil
		}
		key, valStr, ok := strings.Cut(ln.text, ":")
		if !ok {
			return i, fmt.Errorf("line %d: expected key: value, got %q", ln.lineNo, ln.text)
		}
		key = strings.TrimSpace(key)
		valStr = strings.TrimSpace(valStr)
		if seen[key] {
			return i, fmt.Errorf("line %d: duplicate key %q", ln.lineNo, key)
		}
		seen[key] = true

		fv, found := lookupStructFieldByKey(target, key)
		if !found {
			return i, fmt.Errorf("line %d: unknown field %q", ln.lineNo, key)
		}

		switch fv.Kind() {
		case reflect.Struct:
			if valStr != "" {
				return i, fmt.Errorf("line %d: field %q expects a nested mapping, got scalar %q", ln.lineNo, key, valStr)
			}
			i++
			if i >= len(lines) || lines[i].indent <= baseIndent {
				continue
			}
			next, err := parseYAMLStruct(lines, i, lines[i].indent, fv)
			if err != nil {
				return i, err
			}
			i = next
		case reflect.Slice:
			if valStr == "[]" {
				fv.Set(reflect.MakeSlice(fv.Type(), 0, 0))
				i++
				continue
			}
			if valStr != "" {
				if fv.Type().Elem().Kind() == reflect.String {
					if err := assignYAMLStringSlice(fv, valStr, ln.lineNo); err != nil {
						return i, err
					}
					i++
					continue
				}
				return i, fmt.Errorf("line %d: field %q expects a sequence of mappings, got %q", ln.lineNo, key, valStr)
			}
			i++
			if i >= len(lines) || lines[i].indent < baseIndent {
				fv.Set(reflect.MakeSlice(fv.Type(), 0, 0))
				continue
			}
			next, err := parseYAMLSlice(lines, i, lines[i].indent, fv)
			if err != nil {
				return i, err
			}
			i = next
		default:
			if err := assignYAMLScalar(fv, valStr, ln.lineNo, key); err != nil {
				return i, err
			}
			i++
		}
	}
	return i, nil
}

func parseYAMLSlice(lines []yamlLine, start, listIndent int, sliceVal reflect.Value) (int, error) {
	out := reflect.MakeSlice(sliceVal.Type(), 0, 4)
	elemType := sliceVal.Type().Elem()
	i := start
	for i < len(lines) {
		ln := lines[i]
		if ln.indent < listIndent {
			break
		}
		if ln.indent > listIndent {
			return i, fmt.Errorf("line %d: unexpected list indentation at %q", ln.lineNo, ln.text)
		}
		if !strings.HasPrefix(ln.text, "-") {
			break
		}
		rest := strings.TrimSpace(strings.TrimPrefix(ln.text, "-"))
		if elemType.Kind() != reflect.Struct {
			elem := reflect.New(elemType).Elem()
			if err := assignYAMLScalar(elem, rest, ln.lineNo, "list item"); err != nil {
				return i, err
			}
			out = reflect.Append(out, elem)
			i++
			continue
		}
		elem := reflect.New(elemType).Elem()
		var itemLines []yamlLine
		itemIndent := ln.indent + 2
		if rest != "" {
			itemLines = append(itemLines, yamlLine{lineNo: ln.lineNo, indent: itemIndent, text: rest})
		}
		i++
		for i < len(lines) && lines[i].indent >= itemIndent {
			if lines[i].indent == ln.indent && strings.HasPrefix(lines[i].text, "-") {
				break
			}
			itemLines = append(itemLines, lines[i])
			i++
		}
		if len(itemLines) > 0 {
			if _, err := parseYAMLStruct(itemLines, 0, itemLines[0].indent, elem); err != nil {
				return i, err
			}
		}
		out = reflect.Append(out, elem)
	}
	sliceVal.Set(out)
	return i, nil
}

func assignYAMLStringSlice(fv reflect.Value, valStr string, lineNo int) error {
	s := strings.TrimSpace(valStr)
	if !strings.HasPrefix(s, "[") || !strings.HasSuffix(s, "]") {
		return fmt.Errorf("line %d: expected bracketed list [...], got %q", lineNo, valStr)
	}
	inner := strings.TrimSpace(s[1 : len(s)-1])
	if inner == "" {
		fv.Set(reflect.MakeSlice(fv.Type(), 0, 0))
		return nil
	}
	parts := strings.Split(inner, ",")
	out := reflect.MakeSlice(fv.Type(), 0, len(parts))
	for _, p := range parts {
		elem := reflect.New(fv.Type().Elem()).Elem()
		elem.SetString(unquoteYAMLScalar(strings.TrimSpace(p)))
		out = reflect.Append(out, elem)
	}
	fv.Set(out)
	return nil
}

func assignYAMLScalar(fv reflect.Value, valStr string, lineNo int, key string) error {
	if valStr == "" {
		return fmt.Errorf("line %d: empty value for %q", lineNo, key)
	}
	s := unquoteYAMLScalar(valStr)
	switch fv.Kind() {
	case reflect.String:
		fv.SetString(s)
		return nil
	case reflect.Bool:
		b, err := strconv.ParseBool(s)
		if err != nil {
			return fmt.Errorf("line %d: invalid boolean for %q: %q", lineNo, key, valStr)
		}
		fv.SetBool(b)
		return nil
	case reflect.Int, reflect.Int64:
		n, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			return fmt.Errorf("line %d: invalid integer for %q: %q", lineNo, key, valStr)
		}
		fv.SetInt(n)
		return nil
	default:
		return fmt.Errorf("line %d: unsupported scalar type %s for %q", lineNo, fv.Kind(), key)
	}
}

func unquoteYAMLScalar(s string) string {
	if len(s) >= 2 && ((s[0] == '"' && s[len(s)-1] == '"') || (s[0] == '\'' && s[len(s)-1] == '\'')) {
		if s[0] == '"' {
			if u, err := strconv.Unquote(s); err == nil {
				return u
			}
		}
		return s[1 : len(s)-1]
	}
	return s
}

func isCollectorConfigInvocation(args []string) bool {
	for _, arg := range args {
		if arg == "--" {
			break
		}
		name, _, _ := strings.Cut(arg, "=")
		switch name {
		case "-export-default-config", "--export-default-config",
			"-validate-config", "--validate-config":
			return true
		}
	}
	return false
}

func runCollectorConfigCLI(args []string, stdin io.Reader, stdout io.Writer) error {
	var (
		exportDefault bool
		exportPath    string
		validate      bool
		configPath    string
		format        = "yaml"
	)
	for i := 0; i < len(args); i++ {
		arg := args[i]
		name, val, hasVal := strings.Cut(arg, "=")
		switch name {
		case "-export-default-config", "--export-default-config":
			exportDefault = true
			if hasVal {
				exportPath = val
			} else if i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
				i++
				exportPath = args[i]
			}
		case "-validate-config", "--validate-config":
			validate = true
			if hasVal && val != "" && val != "true" && val != "false" {
				configPath = val
			} else if !hasVal && i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
				i++
				configPath = args[i]
			}
		case "-config", "--config":
			if hasVal {
				configPath = val
			} else {
				i++
				if i >= len(args) {
					return &exitCodeError{Code: 2, Err: errors.New("-config requires a path")}
				}
				configPath = args[i]
			}
		case "-format", "--format":
			if hasVal {
				format = val
			} else if i+1 < len(args) {
				i++
				format = args[i]
			}
		case "-json", "--json":
			format = "json"
		default:
			if !strings.HasPrefix(arg, "-") && configPath == "" && validate {
				configPath = arg
				continue
			}
			return &exitCodeError{Code: 2, Err: fmt.Errorf("unknown collector config flag %q", arg)}
		}
	}

	if exportDefault {
		cfg := DefaultCollectorConfig()
		var out []byte
		var err error
		if strings.EqualFold(format, "json") || strings.HasSuffix(strings.ToLower(exportPath), ".json") {
			out, err = FormatCollectorConfigJSON(cfg)
		} else {
			out, err = FormatCollectorConfigYAML(cfg)
		}
		if err != nil {
			return &exitCodeError{Code: 2, Err: err}
		}
		if exportPath != "" && exportPath != "-" {
			if err := os.WriteFile(exportPath, out, 0o644); err != nil {
				return &exitCodeError{Code: 2, Err: err}
			}
			return nil
		}
		_, err = stdout.Write(out)
		return err
	}

	if validate {
		var data []byte
		var err error
		if configPath == "" || configPath == "-" {
			data, err = io.ReadAll(stdin)
		} else {
			data, err = os.ReadFile(configPath)
		}
		if err != nil {
			return &exitCodeError{Code: 2, Err: fmt.Errorf("read config: %w", err)}
		}
		cfg, err := ParseCollectorConfig(data)
		if err != nil {
			return &exitCodeError{Code: 2, Err: err}
		}
		if err := cfg.Validate(); err != nil {
			return &exitCodeError{Code: 2, Err: err}
		}
		return nil
	}

	return &exitCodeError{Code: 2, Err: errors.New("missing -export-default-config or -validate-config")}
}
