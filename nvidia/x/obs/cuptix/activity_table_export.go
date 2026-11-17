package cuptix

import (
	"bytes"
	"encoding/binary"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/systeminfo"
)

// SystemInfo is the canonical system, device, driver, loaded-library, clock,
// power, throttle, and host-CPU contention record exported in the system_info table.
type SystemInfo = systeminfo.SystemInfo

// ErrTableRowCountMismatch is returned when an exported relational table's row
// count does not match the source activity journal 1:1.
var ErrTableRowCountMismatch = errors.New("cuptiactivity: table row count mismatch")

// ErrInvalidParquet is returned when a Parquet buffer fails header, footer, or
// schema validation.
var ErrInvalidParquet = errors.New("cuptiactivity: invalid parquet data")

// Relational table names modeled on Nsight Perf SDK's NvTraceTableSchema.h.
const (
	TableCUDAGPUTrace       = "cuda_gpu_trace"
	TableCUDAAPITrace       = "cuda_api_trace"
	TableCUDAGraphNodeTrace = "cuda_graph_node_trace"
	TableNVTXRangeTrace     = "nvtx_range_trace"
	TablePMCounterTrace     = "pm_counter_trace"
	TableSystemInfo         = "system_info"
)

// AllTraceTables returns the canonical NvTraceTableSchema.h table names in
// deterministic export order.
func AllTraceTables() []string {
	return []string{
		TableCUDAGPUTrace,
		TableCUDAAPITrace,
		TableCUDAGraphNodeTrace,
		TableNVTXRangeTrace,
		TablePMCounterTrace,
		TableSystemInfo,
	}
}

// ColumnType identifies the physical column storage type in Parquet and schema
// verification.
type ColumnType string

const (
	ColumnTypeInt64     ColumnType = "INT64"
	ColumnTypeInt32     ColumnType = "INT32"
	ColumnTypeDouble    ColumnType = "DOUBLE"
	ColumnTypeByteArray ColumnType = "BYTE_ARRAY"
	ColumnTypeBoolean   ColumnType = "BOOLEAN"
)

// ColumnSchema defines one column in an NvTraceTableSchema.h relational table.
type ColumnSchema struct {
	Name        string     `json:"name"`
	Type        ColumnType `json:"type"`
	LogicalType string     `json:"logical_type,omitempty"`
}

// TableSchema returns the NvTraceTableSchema.h column layout for the named table.
func TableSchema(tableName string) ([]ColumnSchema, error) {
	switch tableName {
	case TableCUDAGPUTrace:
		return []ColumnSchema{
			{Name: "start_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "end_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "duration_ns", Type: ColumnTypeInt64, LogicalType: "DURATION_NS"},
			{Name: "queued_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "submitted_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "device_id", Type: ColumnTypeInt32},
			{Name: "context_id", Type: ColumnTypeInt32},
			{Name: "stream_id", Type: ColumnTypeInt32},
			{Name: "correlation_id", Type: ColumnTypeInt32},
			{Name: "runtime_correlation_id", Type: ColumnTypeInt32},
			{Name: "kind", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "name", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "grid_x", Type: ColumnTypeInt32},
			{Name: "grid_y", Type: ColumnTypeInt32},
			{Name: "grid_z", Type: ColumnTypeInt32},
			{Name: "block_x", Type: ColumnTypeInt32},
			{Name: "block_y", Type: ColumnTypeInt32},
			{Name: "block_z", Type: ColumnTypeInt32},
			{Name: "registers_per_thread", Type: ColumnTypeInt32},
			{Name: "static_shared_memory_bytes", Type: ColumnTypeInt32},
			{Name: "dynamic_shared_memory_bytes", Type: ColumnTypeInt32},
			{Name: "local_memory_per_thread_bytes", Type: ColumnTypeInt32},
			{Name: "local_memory_total_bytes", Type: ColumnTypeInt64},
			{Name: "bytes", Type: ColumnTypeInt64},
			{Name: "copy_kind", Type: ColumnTypeInt32},
			{Name: "src_memory_kind", Type: ColumnTypeInt32},
			{Name: "dst_memory_kind", Type: ColumnTypeInt32},
			{Name: "graph_id", Type: ColumnTypeInt32},
			{Name: "graph_node_id", Type: ColumnTypeInt64},
			{Name: "source_graph_id", Type: ColumnTypeInt32},
			{Name: "source_graph_node_id", Type: ColumnTypeInt64},
			{Name: "device_launched", Type: ColumnTypeBoolean},
		}, nil
	case TableCUDAAPITrace:
		return []ColumnSchema{
			{Name: "start_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "end_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "duration_ns", Type: ColumnTypeInt64, LogicalType: "DURATION_NS"},
			{Name: "process_id", Type: ColumnTypeInt32},
			{Name: "thread_id", Type: ColumnTypeInt32},
			{Name: "correlation_id", Type: ColumnTypeInt32},
			{Name: "callback_id", Type: ColumnTypeInt32},
			{Name: "domain", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "name", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "return_value", Type: ColumnTypeInt32},
		}, nil
	case TableCUDAGraphNodeTrace:
		return []ColumnSchema{
			{Name: "start_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "end_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "duration_ns", Type: ColumnTypeInt64, LogicalType: "DURATION_NS"},
			{Name: "device_id", Type: ColumnTypeInt32},
			{Name: "context_id", Type: ColumnTypeInt32},
			{Name: "stream_id", Type: ColumnTypeInt32},
			{Name: "correlation_id", Type: ColumnTypeInt32},
			{Name: "graph_id", Type: ColumnTypeInt32},
			{Name: "graph_node_id", Type: ColumnTypeInt64},
			{Name: "source_graph_id", Type: ColumnTypeInt32},
			{Name: "source_graph_node_id", Type: ColumnTypeInt64},
			{Name: "node_kind", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "name", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "device_launched", Type: ColumnTypeBoolean},
		}, nil
	case TableNVTXRangeTrace:
		return []ColumnSchema{
			{Name: "start_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "end_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "duration_ns", Type: ColumnTypeInt64, LogicalType: "DURATION_NS"},
			{Name: "process_id", Type: ColumnTypeInt32},
			{Name: "thread_id", Type: ColumnTypeInt32},
			{Name: "correlation_id", Type: ColumnTypeInt32},
			{Name: "domain", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "category", Type: ColumnTypeInt32},
			{Name: "name", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "payload_int64", Type: ColumnTypeInt64},
			{Name: "external_id", Type: ColumnTypeInt64},
		}, nil
	case TablePMCounterTrace:
		return []ColumnSchema{
			{Name: "start_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "end_ns", Type: ColumnTypeInt64, LogicalType: "TIMESTAMP_NS"},
			{Name: "duration_ns", Type: ColumnTypeInt64, LogicalType: "DURATION_NS"},
			{Name: "device_id", Type: ColumnTypeInt32},
			{Name: "sample_index", Type: ColumnTypeInt64},
			{Name: "counter_name", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "counter_value", Type: ColumnTypeDouble},
			{Name: "unit", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
		}, nil
	case TableSystemInfo:
		return []ColumnSchema{
			{Name: "host", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "os", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "arch", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "gpu_index", Type: ColumnTypeInt32},
			{Name: "gpu_name", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "uuid", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "sm_arch", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "sm_count", Type: ColumnTypeInt32},
			{Name: "l2_cache_bytes", Type: ColumnTypeInt64},
			{Name: "driver_version", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "cuda_driver_version", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "cuda_runtime_version", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "cuda_toolkit_version", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "cublaslt_version", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "nvrtc_version", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "cuda_libs_json", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "nvcc_version", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "start_sm_clock_mhz", Type: ColumnTypeInt32},
			{Name: "end_sm_clock_mhz", Type: ColumnTypeInt32},
			{Name: "max_sm_clock_mhz", Type: ColumnTypeInt32},
			{Name: "start_power_mw", Type: ColumnTypeInt32},
			{Name: "end_power_mw", Type: ColumnTypeInt32},
			{Name: "power_limit_mw", Type: ColumnTypeInt32},
			{Name: "throttle_reasons_bitmask", Type: ColumnTypeInt64},
			{Name: "host_load_avg_start", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "host_load_avg_end", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "host_top_cpu_procs", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "host_cpu_contended", Type: ColumnTypeBoolean},
			{Name: "engine_name", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "git_commit", Type: ColumnTypeByteArray, LogicalType: "UTF8"},
			{Name: "git_dirty", Type: ColumnTypeBoolean},
		}, nil
	default:
		return nil, fmt.Errorf("cuptiactivity: unknown trace table %q", tableName)
	}
}

// NVTXRangeRecord represents an NVTX host range annotation for relational export.
type NVTXRangeRecord struct {
	StartNs       uint64
	EndNs         uint64
	ProcessID     uint32
	ThreadID      uint32
	CorrelationID uint32
	Domain        string
	Category      int32
	Name          string
	PayloadInt64  int64
	ExternalID    uint64
}

// PMCounterRecord represents a single hardware performance monitor counter
// sample for relational export.
type PMCounterRecord struct {
	StartNs      uint64
	EndNs        uint64
	DeviceID     uint32
	SampleIndex  int64
	CounterName  string
	CounterValue float64
	Unit         string
}

// ActivityJournal bundles CUPTI activity records, optional NVTX ranges,
// optional PM counter samples, and canonical SystemInfo for flat relational
// table export.
type ActivityJournal struct {
	Records    []ActivityRecord
	NVTXRanges []NVTXRangeRecord
	PMCounters []PMCounterRecord
	SystemInfo *SystemInfo
}

// ExportedTable holds the schema and typed rows of one relational table.
// Each row has len(Row) == len(Columns), with values typed as int64, int32,
// float64, string, or bool matching ColumnSchema.Type.
type ExportedTable struct {
	Name    string
	Columns []ColumnSchema
	Rows    [][]any
}

// TableBundle holds all 6 NvTraceTableSchema.h relational tables projected from
// an ActivityJournal.
type TableBundle struct {
	Tables map[string]*ExportedTable
}

// BuildTableBundle projects an ActivityJournal into the 6 NvTraceTableSchema.h
// relational tables and verifies 1:1 row-count conservation before returning.
func BuildTableBundle(j ActivityJournal) (*TableBundle, error) {
	bundle := &TableBundle{
		Tables: make(map[string]*ExportedTable, len(AllTraceTables())),
	}
	for _, name := range AllTraceTables() {
		cols, err := TableSchema(name)
		if err != nil {
			return nil, err
		}
		bundle.Tables[name] = &ExportedTable{
			Name:    name,
			Columns: cols,
		}
	}

	gpuTable := bundle.Tables[TableCUDAGPUTrace]
	apiTable := bundle.Tables[TableCUDAAPITrace]
	graphTable := bundle.Tables[TableCUDAGraphNodeTrace]
	nvtxTable := bundle.Tables[TableNVTXRangeTrace]
	pmTable := bundle.Tables[TablePMCounterTrace]
	sysTable := bundle.Tables[TableSystemInfo]

	for _, r := range j.Records {
		dur := int64(0)
		if r.End >= r.Start {
			dur = int64(r.End - r.Start)
		}
		if isGPUTraceRecord(r) {
			name := r.Name
			if name == "" {
				name = gpuKindLabel(r.Kind)
			}
			gpuTable.Rows = append(gpuTable.Rows, []any{
				int64(r.Start),
				int64(r.End),
				dur,
				int64(r.Queued),
				int64(r.Submitted),
				int32(r.DeviceID),
				int32(r.ContextID),
				int32(r.StreamID),
				int32(r.CorrelationID),
				int32(r.RuntimeCorrelationID),
				gpuKindLabel(r.Kind),
				name,
				r.Grid[0],
				r.Grid[1],
				r.Grid[2],
				r.Block[0],
				r.Block[1],
				r.Block[2],
				int32(r.RegistersPerThread),
				r.StaticSharedMemory,
				r.DynamicSharedMemory,
				int32(r.LocalMemoryPerThread),
				int64(r.LocalMemoryTotal),
				int64(r.Bytes),
				int32(r.CopyKind),
				int32(r.SourceMemoryKind),
				int32(r.DestinationMemoryKind),
				int32(r.GraphID),
				int64(r.GraphNodeID),
				int32(r.SourceGraphID),
				int64(r.SourceGraphNodeID),
				r.DeviceLaunched,
			})
		}
		if isAPITraceRecord(r) {
			name := r.Name
			if name == "" {
				name = apiDomainLabel(r.Kind)
			}
			apiTable.Rows = append(apiTable.Rows, []any{
				int64(r.Start),
				int64(r.End),
				dur,
				int32(r.ProcessID),
				int32(r.ThreadID),
				int32(r.CorrelationID),
				int32(r.CallbackID),
				apiDomainLabel(r.Kind),
				name,
				int32(r.ReturnValue),
			})
		}
		if isGraphNodeTraceRecord(r) {
			name := r.Name
			if name == "" {
				name = graphNodeKindLabel(r.Kind)
			}
			graphTable.Rows = append(graphTable.Rows, []any{
				int64(r.Start),
				int64(r.End),
				dur,
				int32(r.DeviceID),
				int32(r.ContextID),
				int32(r.StreamID),
				int32(r.CorrelationID),
				int32(r.GraphID),
				int64(r.GraphNodeID),
				int32(r.SourceGraphID),
				int64(r.SourceGraphNodeID),
				graphNodeKindLabel(r.Kind),
				name,
				r.DeviceLaunched,
			})
		}
		if isNVTXRecord(r) {
			name := r.Name
			if name == "" {
				name = r.ExternalKind.String()
			}
			nvtxTable.Rows = append(nvtxTable.Rows, []any{
				int64(r.Start),
				int64(r.End),
				dur,
				int32(r.ProcessID),
				int32(r.ThreadID),
				int32(r.CorrelationID),
				"cupti_external",
				int32(r.ExternalKind),
				name,
				int64(0),
				int64(r.ExternalID),
			})
		}
	}

	for _, nr := range j.NVTXRanges {
		dur := int64(0)
		if nr.EndNs >= nr.StartNs {
			dur = int64(nr.EndNs - nr.StartNs)
		}
		domain := nr.Domain
		if domain == "" {
			domain = "default"
		}
		nvtxTable.Rows = append(nvtxTable.Rows, []any{
			int64(nr.StartNs),
			int64(nr.EndNs),
			dur,
			int32(nr.ProcessID),
			int32(nr.ThreadID),
			int32(nr.CorrelationID),
			domain,
			nr.Category,
			nr.Name,
			nr.PayloadInt64,
			int64(nr.ExternalID),
		})
	}

	for _, pm := range j.PMCounters {
		dur := int64(0)
		if pm.EndNs >= pm.StartNs {
			dur = int64(pm.EndNs - pm.StartNs)
		}
		pmTable.Rows = append(pmTable.Rows, []any{
			int64(pm.StartNs),
			int64(pm.EndNs),
			dur,
			int32(pm.DeviceID),
			pm.SampleIndex,
			pm.CounterName,
			pm.CounterValue,
			pm.Unit,
		})
	}

	if j.SystemInfo != nil {
		s := j.SystemInfo
		libsJSON := "{}"
		if len(s.CUDALibs) > 0 {
			if b, err := json.Marshal(s.CUDALibs); err == nil {
				libsJSON = string(b)
			}
		}
		loadStart := fmt.Sprintf("%.2f %.2f %.2f", s.HostLoadAvgStart[0], s.HostLoadAvgStart[1], s.HostLoadAvgStart[2])
		loadEnd := fmt.Sprintf("%.2f %.2f %.2f", s.HostLoadAvgEnd[0], s.HostLoadAvgEnd[1], s.HostLoadAvgEnd[2])
		sysTable.Rows = append(sysTable.Rows, []any{
			s.Host,
			s.OS,
			s.Arch,
			int32(s.GPUIndex),
			s.GPUName,
			s.UUID,
			s.SMArch,
			int32(s.SMCount),
			s.L2CacheBytes,
			s.DriverVersion,
			s.CUDADriverVersion,
			s.CUDARuntimeVersion,
			s.CUDAToolkitVersion,
			s.CuBLASLtVersion,
			s.NVRTCVersion,
			libsJSON,
			s.NVCCVersion,
			int32(s.StartSMClockMHz),
			int32(s.EndSMClockMHz),
			int32(s.MaxSMClockMHz),
			int32(s.StartPowerMW),
			int32(s.EndPowerMW),
			int32(s.PowerLimitMW),
			int64(s.ThrottleReasonsBitmask),
			loadStart,
			loadEnd,
			strings.Join(s.HostTopCPUProcs, ";"),
			s.HostCPUContended,
			s.EngineName,
			s.GitCommit,
			s.GitDirty,
		})
	}

	if err := bundle.ValidateRowConservation(j); err != nil {
		return nil, err
	}
	return bundle, nil
}

func isGPUTraceRecord(r ActivityRecord) bool {
	switch r.Kind {
	case cupti.ActivityKindConcurrentKernel, cupti.ActivityKindKernel, cupti.ActivityKindMemcpy, cupti.ActivityKindMemset:
		return true
	default:
		return false
	}
}

func isAPITraceRecord(r ActivityRecord) bool {
	switch r.Kind {
	case cupti.ActivityKindDriver, cupti.ActivityKindRuntime, cupti.ActivityKindSynchronization:
		return true
	default:
		return false
	}
}

func isGraphNodeTraceRecord(r ActivityRecord) bool {
	if r.Kind == cupti.ActivityKindGraphTrace {
		return true
	}
	return isGPUTraceRecord(r) && (r.GraphID != 0 || r.GraphNodeID != 0)
}

func isNVTXRecord(r ActivityRecord) bool {
	return r.Kind == cupti.ActivityKindMarker || r.Kind == cupti.ActivityKindExternalCorrelation
}

func gpuKindLabel(k cupti.ActivityKind) string {
	switch k {
	case cupti.ActivityKindConcurrentKernel, cupti.ActivityKindKernel:
		return "KERNEL"
	case cupti.ActivityKindMemcpy:
		return "MEMCPY"
	case cupti.ActivityKindMemset:
		return "MEMSET"
	default:
		return k.String()
	}
}

func apiDomainLabel(k cupti.ActivityKind) string {
	switch k {
	case cupti.ActivityKindDriver:
		return "CUDA_DRIVER"
	case cupti.ActivityKindRuntime:
		return "CUDA_RUNTIME"
	case cupti.ActivityKindSynchronization:
		return "CUDA_SYNC"
	default:
		return k.String()
	}
}

func graphNodeKindLabel(k cupti.ActivityKind) string {
	switch k {
	case cupti.ActivityKindGraphTrace:
		return "GRAPH_EXEC"
	case cupti.ActivityKindConcurrentKernel, cupti.ActivityKindKernel:
		return "KERNEL_NODE"
	case cupti.ActivityKindMemcpy:
		return "MEMCPY_NODE"
	case cupti.ActivityKindMemset:
		return "MEMSET_NODE"
	default:
		return k.String()
	}
}

// ExpectedTableRowCounts returns the exact 1:1 row counts expected in each of
// the 6 NvTraceTableSchema.h tables for the given ActivityJournal.
func ExpectedTableRowCounts(j ActivityJournal) map[string]int {
	counts := map[string]int{
		TableCUDAGPUTrace:       0,
		TableCUDAAPITrace:       0,
		TableCUDAGraphNodeTrace: 0,
		TableNVTXRangeTrace:     len(j.NVTXRanges),
		TablePMCounterTrace:     len(j.PMCounters),
		TableSystemInfo:         0,
	}
	if j.SystemInfo != nil {
		counts[TableSystemInfo] = 1
	}
	for _, r := range j.Records {
		if isGPUTraceRecord(r) {
			counts[TableCUDAGPUTrace]++
		}
		if isAPITraceRecord(r) {
			counts[TableCUDAAPITrace]++
		}
		if isGraphNodeTraceRecord(r) {
			counts[TableCUDAGraphNodeTrace]++
		}
		if isNVTXRecord(r) {
			counts[TableNVTXRangeTrace]++
		}
	}
	return counts
}

// ValidateRowConservation verifies that every table in b is present, has a
// schema matching TableSchema, and has a row count matching ExpectedTableRowCounts(j) 1:1.
func (b *TableBundle) ValidateRowConservation(j ActivityJournal) error {
	if b == nil {
		return fmt.Errorf("%w: nil TableBundle", ErrTableRowCountMismatch)
	}
	wantCounts := ExpectedTableRowCounts(j)
	for _, name := range AllTraceTables() {
		tbl, ok := b.Tables[name]
		if !ok || tbl == nil {
			return fmt.Errorf("%w: missing table %q", ErrTableRowCountMismatch, name)
		}
		wantSchema, err := TableSchema(name)
		if err != nil {
			return err
		}
		if len(tbl.Columns) != len(wantSchema) {
			return fmt.Errorf("cuptiactivity: table %q has %d columns, want %d", name, len(tbl.Columns), len(wantSchema))
		}
		for i, col := range wantSchema {
			if tbl.Columns[i].Name != col.Name || tbl.Columns[i].Type != col.Type {
				return fmt.Errorf("cuptiactivity: table %q column %d = (%s,%s), want (%s,%s)",
					name, i, tbl.Columns[i].Name, tbl.Columns[i].Type, col.Name, col.Type)
			}
		}
		if got, want := len(tbl.Rows), wantCounts[name]; got != want {
			return fmt.Errorf("%w: table %q has %d rows, want %d", ErrTableRowCountMismatch, name, got, want)
		}
		for rowIdx, row := range tbl.Rows {
			if len(row) != len(wantSchema) {
				return fmt.Errorf("cuptiactivity: table %q row %d has %d values, want %d", name, rowIdx, len(row), len(wantSchema))
			}
		}
	}
	return nil
}

// WriteTableCSV writes t as a flat RFC 4180 CSV with a header row matching t.Columns.
func WriteTableCSV(w io.Writer, t *ExportedTable) error {
	if w == nil || t == nil {
		return errors.New("cuptiactivity: nil CSV writer or table")
	}
	cw := csv.NewWriter(w)
	header := make([]string, len(t.Columns))
	for i, c := range t.Columns {
		header[i] = c.Name
	}
	if err := cw.Write(header); err != nil {
		return err
	}
	record := make([]string, len(t.Columns))
	for rowIdx, row := range t.Rows {
		if len(row) != len(t.Columns) {
			return fmt.Errorf("cuptiactivity: table %q row %d has %d columns, want %d", t.Name, rowIdx, len(row), len(t.Columns))
		}
		for colIdx, col := range t.Columns {
			val, err := formatCellCSV(col.Type, row[colIdx])
			if err != nil {
				return fmt.Errorf("cuptiactivity: table %q row %d col %q: %w", t.Name, rowIdx, col.Name, err)
			}
			record[colIdx] = val
		}
		if err := cw.Write(record); err != nil {
			return err
		}
	}
	cw.Flush()
	return cw.Error()
}

// ReadTableCSV reads a flat CSV for tableName and parses each cell according to TableSchema(tableName).
func ReadTableCSV(r io.Reader, tableName string) (*ExportedTable, error) {
	schema, err := TableSchema(tableName)
	if err != nil {
		return nil, err
	}
	cr := csv.NewReader(r)
	records, err := cr.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("cuptiactivity: read CSV %q: %w", tableName, err)
	}
	if len(records) == 0 {
		return nil, fmt.Errorf("cuptiactivity: empty CSV for %q", tableName)
	}
	header := records[0]
	if len(header) != len(schema) {
		return nil, fmt.Errorf("cuptiactivity: CSV %q header has %d columns, want %d", tableName, len(header), len(schema))
	}
	for i, col := range schema {
		if header[i] != col.Name {
			return nil, fmt.Errorf("cuptiactivity: CSV %q column %d = %q, want %q", tableName, i, header[i], col.Name)
		}
	}
	out := &ExportedTable{
		Name:    tableName,
		Columns: schema,
		Rows:    make([][]any, 0, len(records)-1),
	}
	for rowIdx, rec := range records[1:] {
		if len(rec) != len(schema) {
			return nil, fmt.Errorf("cuptiactivity: CSV %q row %d has %d fields, want %d", tableName, rowIdx, len(rec), len(schema))
		}
		row := make([]any, len(schema))
		for colIdx, col := range schema {
			v, err := parseCellCSV(col.Type, rec[colIdx])
			if err != nil {
				return nil, fmt.Errorf("cuptiactivity: CSV %q row %d col %q: %w", tableName, rowIdx, col.Name, err)
			}
			row[colIdx] = v
		}
		out.Rows = append(out.Rows, row)
	}
	return out, nil
}

func formatCellCSV(ct ColumnType, v any) (string, error) {
	switch ct {
	case ColumnTypeInt64:
		n, ok := v.(int64)
		if !ok {
			return "", fmt.Errorf("got %T, want int64", v)
		}
		return strconv.FormatInt(n, 10), nil
	case ColumnTypeInt32:
		n, ok := v.(int32)
		if !ok {
			return "", fmt.Errorf("got %T, want int32", v)
		}
		return strconv.FormatInt(int64(n), 10), nil
	case ColumnTypeDouble:
		f, ok := v.(float64)
		if !ok {
			return "", fmt.Errorf("got %T, want float64", v)
		}
		return strconv.FormatFloat(f, 'g', -1, 64), nil
	case ColumnTypeByteArray:
		s, ok := v.(string)
		if !ok {
			return "", fmt.Errorf("got %T, want string", v)
		}
		return s, nil
	case ColumnTypeBoolean:
		b, ok := v.(bool)
		if !ok {
			return "", fmt.Errorf("got %T, want bool", v)
		}
		return strconv.FormatBool(b), nil
	default:
		return "", fmt.Errorf("unsupported column type %q", ct)
	}
}

func parseCellCSV(ct ColumnType, s string) (any, error) {
	switch ct {
	case ColumnTypeInt64:
		return strconv.ParseInt(s, 10, 64)
	case ColumnTypeInt32:
		v, err := strconv.ParseInt(s, 10, 32)
		return int32(v), err
	case ColumnTypeDouble:
		return strconv.ParseFloat(s, 64)
	case ColumnTypeByteArray:
		return s, nil
	case ColumnTypeBoolean:
		return strconv.ParseBool(s)
	default:
		return nil, fmt.Errorf("unsupported column type %q", ct)
	}
}

// Apache Parquet v1 constants (parquet.thrift + Compact Protocol).
var parquetMagic = [4]byte{'P', 'A', 'R', '1'}

const (
	parquetTypeBoolean   int32 = 0
	parquetTypeInt32     int32 = 1
	parquetTypeInt64     int32 = 2
	parquetTypeDouble    int32 = 5
	parquetTypeByteArray int32 = 6

	parquetRepetitionRequired int32 = 0
	parquetEncodingPlain      int32 = 0
	parquetCodecUncompressed  int32 = 0
	parquetPageTypeDataPage   int32 = 0
	parquetConvertedTypeUTF8  int32 = 0
)

func toParquetPhysicalType(ct ColumnType) (int32, error) {
	switch ct {
	case ColumnTypeBoolean:
		return parquetTypeBoolean, nil
	case ColumnTypeInt32:
		return parquetTypeInt32, nil
	case ColumnTypeInt64:
		return parquetTypeInt64, nil
	case ColumnTypeDouble:
		return parquetTypeDouble, nil
	case ColumnTypeByteArray:
		return parquetTypeByteArray, nil
	default:
		return 0, fmt.Errorf("unsupported column type %q", ct)
	}
}

func fromParquetPhysicalType(pt int32) (ColumnType, error) {
	switch pt {
	case parquetTypeBoolean:
		return ColumnTypeBoolean, nil
	case parquetTypeInt32:
		return ColumnTypeInt32, nil
	case parquetTypeInt64:
		return ColumnTypeInt64, nil
	case parquetTypeDouble:
		return ColumnTypeDouble, nil
	case parquetTypeByteArray:
		return ColumnTypeByteArray, nil
	default:
		return "", fmt.Errorf("%w: unsupported physical type %d", ErrInvalidParquet, pt)
	}
}

type parquetColChunkMeta struct {
	name       string
	physType   int32
	numValues  int64
	dataOffset int64
	totalSize  int64
}

// WriteTableParquet serializes t as a pure-Go Apache Parquet v1 ("PAR1") binary
// stream using uncompressed PLAIN column pages and Compact-Protocol Thrift
// FileMetaData (zero cgo or external dependencies).
func WriteTableParquet(w io.Writer, t *ExportedTable) error {
	if w == nil || t == nil {
		return errors.New("cuptiactivity: nil Parquet writer or table")
	}
	numRows := int64(len(t.Rows))
	for rowIdx, row := range t.Rows {
		if len(row) != len(t.Columns) {
			return fmt.Errorf("cuptiactivity: table %q row %d has %d columns, want %d", t.Name, rowIdx, len(row), len(t.Columns))
		}
	}

	var buf bytes.Buffer
	buf.Write(parquetMagic[:])

	chunks := make([]parquetColChunkMeta, len(t.Columns))
	var totalByteSize int64

	for colIdx, col := range t.Columns {
		physType, err := toParquetPhysicalType(col.Type)
		if err != nil {
			return err
		}
		valuesBuf, err := encodeParquetPlainValues(col.Type, t.Rows, colIdx)
		if err != nil {
			return fmt.Errorf("cuptiactivity: table %q col %q: %w", t.Name, col.Name, err)
		}
		pageHdr := encodeParquetDataPageHeader(int32(numRows), int32(len(valuesBuf)))
		chunkOffset := int64(buf.Len())
		buf.Write(pageHdr)
		buf.Write(valuesBuf)
		chunkSize := int64(len(pageHdr) + len(valuesBuf))
		totalByteSize += chunkSize
		chunks[colIdx] = parquetColChunkMeta{
			name:       col.Name,
			physType:   physType,
			numValues:  numRows,
			dataOffset: chunkOffset,
			totalSize:  chunkSize,
		}
	}

	footerBytes := encodeParquetFileMetaData(t.Name, t.Columns, numRows, totalByteSize, chunks)
	buf.Write(footerBytes)
	var footerLen [4]byte
	binary.LittleEndian.PutUint32(footerLen[:], uint32(len(footerBytes)))
	buf.Write(footerLen[:])
	buf.Write(parquetMagic[:])

	_, err := w.Write(buf.Bytes())
	return err
}

func encodeParquetPlainValues(ct ColumnType, rows [][]any, colIdx int) ([]byte, error) {
	var b bytes.Buffer
	switch ct {
	case ColumnTypeInt64:
		var tmp [8]byte
		for _, row := range rows {
			v, ok := row[colIdx].(int64)
			if !ok {
				return nil, fmt.Errorf("got %T, want int64", row[colIdx])
			}
			binary.LittleEndian.PutUint64(tmp[:], uint64(v))
			b.Write(tmp[:])
		}
	case ColumnTypeInt32:
		var tmp [4]byte
		for _, row := range rows {
			v, ok := row[colIdx].(int32)
			if !ok {
				return nil, fmt.Errorf("got %T, want int32", row[colIdx])
			}
			binary.LittleEndian.PutUint32(tmp[:], uint32(v))
			b.Write(tmp[:])
		}
	case ColumnTypeDouble:
		var tmp [8]byte
		for _, row := range rows {
			v, ok := row[colIdx].(float64)
			if !ok {
				return nil, fmt.Errorf("got %T, want float64", row[colIdx])
			}
			binary.LittleEndian.PutUint64(tmp[:], math.Float64bits(v))
			b.Write(tmp[:])
		}
	case ColumnTypeByteArray:
		var tmp [4]byte
		for _, row := range rows {
			s, ok := row[colIdx].(string)
			if !ok {
				return nil, fmt.Errorf("got %T, want string", row[colIdx])
			}
			binary.LittleEndian.PutUint32(tmp[:], uint32(len(s)))
			b.Write(tmp[:])
			b.WriteString(s)
		}
	case ColumnTypeBoolean:
		if len(rows) > 0 {
			packed := make([]byte, (len(rows)+7)/8)
			for i, row := range rows {
				v, ok := row[colIdx].(bool)
				if !ok {
					return nil, fmt.Errorf("got %T, want bool", row[colIdx])
				}
				if v {
					packed[i/8] |= 1 << uint(i%8)
				}
			}
			b.Write(packed)
		}
	default:
		return nil, fmt.Errorf("unsupported column type %q", ct)
	}
	return b.Bytes(), nil
}

// ReadTableParquet parses a pure-Go Apache Parquet v1 ("PAR1") binary buffer
// and returns the decoded ExportedTable (including schema, column types, and rows).
func ReadTableParquet(data []byte) (*ExportedTable, error) {
	if len(data) < 12 {
		return nil, fmt.Errorf("%w: buffer too short (%d bytes)", ErrInvalidParquet, len(data))
	}
	if !bytes.Equal(data[:4], parquetMagic[:]) || !bytes.Equal(data[len(data)-4:], parquetMagic[:]) {
		return nil, fmt.Errorf("%w: missing PAR1 magic bytes", ErrInvalidParquet)
	}
	footerLen := int(binary.LittleEndian.Uint32(data[len(data)-8 : len(data)-4]))
	footerStart := len(data) - 8 - footerLen
	if footerLen <= 0 || footerStart < 4 {
		return nil, fmt.Errorf("%w: invalid footer length %d", ErrInvalidParquet, footerLen)
	}
	footer := data[footerStart : len(data)-8]
	tableName, cols, numRows, chunks, err := decodeParquetFileMetaData(footer)
	if err != nil {
		return nil, err
	}
	if len(chunks) != len(cols) {
		return nil, fmt.Errorf("%w: %d column chunks for %d schema columns", ErrInvalidParquet, len(chunks), len(cols))
	}

	rows := make([][]any, numRows)
	for r := range rows {
		rows[r] = make([]any, len(cols))
	}

	for colIdx, col := range cols {
		ch := chunks[colIdx]
		if ch.numValues != numRows {
			return nil, fmt.Errorf("%w: column %q has %d values, want %d", ErrInvalidParquet, col.Name, ch.numValues, numRows)
		}
		if ch.dataOffset < 4 || ch.totalSize < 0 || ch.dataOffset+ch.totalSize > int64(footerStart) {
			return nil, fmt.Errorf("%w: column %q chunk [%d, +%d) out of bounds", ErrInvalidParquet, col.Name, ch.dataOffset, ch.totalSize)
		}
		chunkBytes := data[ch.dataOffset : ch.dataOffset+ch.totalSize]
		pageVals, valBytes, err := decodeParquetDataPageHeader(chunkBytes)
		if err != nil {
			return nil, fmt.Errorf("%w: column %q page header: %v", ErrInvalidParquet, col.Name, err)
		}
		if int64(pageVals) != numRows {
			return nil, fmt.Errorf("%w: column %q page has %d values, want %d", ErrInvalidParquet, col.Name, pageVals, numRows)
		}
		if err := decodeParquetPlainValues(col.Type, valBytes, int(numRows), rows, colIdx); err != nil {
			return nil, fmt.Errorf("%w: column %q values: %v", ErrInvalidParquet, col.Name, err)
		}
	}

	return &ExportedTable{
		Name:    tableName,
		Columns: cols,
		Rows:    rows,
	}, nil
}

func decodeParquetPlainValues(ct ColumnType, data []byte, numRows int, rows [][]any, colIdx int) error {
	switch ct {
	case ColumnTypeInt64:
		if len(data) != numRows*8 {
			return fmt.Errorf("int64 byte length %d != %d", len(data), numRows*8)
		}
		for i := 0; i < numRows; i++ {
			rows[i][colIdx] = int64(binary.LittleEndian.Uint64(data[i*8 : (i+1)*8]))
		}
	case ColumnTypeInt32:
		if len(data) != numRows*4 {
			return fmt.Errorf("int32 byte length %d != %d", len(data), numRows*4)
		}
		for i := 0; i < numRows; i++ {
			rows[i][colIdx] = int32(binary.LittleEndian.Uint32(data[i*4 : (i+1)*4]))
		}
	case ColumnTypeDouble:
		if len(data) != numRows*8 {
			return fmt.Errorf("double byte length %d != %d", len(data), numRows*8)
		}
		for i := 0; i < numRows; i++ {
			bits := binary.LittleEndian.Uint64(data[i*8 : (i+1)*8])
			rows[i][colIdx] = math.Float64frombits(bits)
		}
	case ColumnTypeByteArray:
		off := 0
		for i := 0; i < numRows; i++ {
			if off+4 > len(data) {
				return errors.New("truncated byte_array length")
			}
			n := int(binary.LittleEndian.Uint32(data[off : off+4]))
			off += 4
			if n < 0 || off+n > len(data) {
				return errors.New("truncated byte_array payload")
			}
			rows[i][colIdx] = string(data[off : off+n])
			off += n
		}
		if off != len(data) {
			return fmt.Errorf("trailing byte_array bytes (%d != %d)", off, len(data))
		}
	case ColumnTypeBoolean:
		need := (numRows + 7) / 8
		if len(data) != need {
			return fmt.Errorf("boolean byte length %d != %d", len(data), need)
		}
		for i := 0; i < numRows; i++ {
			rows[i][colIdx] = (data[i/8] & (1 << uint(i%8))) != 0
		}
	default:
		return fmt.Errorf("unsupported column type %q", ct)
	}
	return nil
}

// Compact-Protocol Thrift encoder/decoder for Apache Parquet v1 headers & FileMetaData.
const (
	thriftCTStop   byte = 0x00
	thriftCTI32    byte = 0x05
	thriftCTI64    byte = 0x06
	thriftCTBinary byte = 0x08
	thriftCTList   byte = 0x09
	thriftCTStruct byte = 0x0C
)

type thriftCompactWriter struct {
	buf       bytes.Buffer
	lastField int16
	stack     []int16
}

func (w *thriftCompactWriter) beginStruct(fieldID int16) {
	w.writeFieldHeader(fieldID, thriftCTStruct)
	w.stack = append(w.stack, w.lastField)
	w.lastField = 0
}

func (w *thriftCompactWriter) endStruct() {
	w.buf.WriteByte(thriftCTStop)
	if len(w.stack) > 0 {
		w.lastField = w.stack[len(w.stack)-1]
		w.stack = w.stack[:len(w.stack)-1]
	}
}

func (w *thriftCompactWriter) writeFieldHeader(fieldID int16, ctype byte) {
	delta := fieldID - w.lastField
	if delta > 0 && delta <= 15 {
		w.buf.WriteByte(byte(delta<<4) | ctype)
	} else {
		w.buf.WriteByte(ctype)
		w.writeZigZag32(int32(fieldID))
	}
	w.lastField = fieldID
}

func (w *thriftCompactWriter) writeI32(fieldID int16, v int32) {
	w.writeFieldHeader(fieldID, thriftCTI32)
	w.writeZigZag32(v)
}

func (w *thriftCompactWriter) writeI64(fieldID int16, v int64) {
	w.writeFieldHeader(fieldID, thriftCTI64)
	w.writeZigZag64(v)
}

func (w *thriftCompactWriter) writeString(fieldID int16, s string) {
	w.writeFieldHeader(fieldID, thriftCTBinary)
	w.writeUvarint(uint64(len(s)))
	w.buf.WriteString(s)
}

func (w *thriftCompactWriter) beginList(fieldID int16, elemType byte, count int) {
	w.writeFieldHeader(fieldID, thriftCTList)
	if count < 15 {
		w.buf.WriteByte(byte(count<<4) | elemType)
	} else {
		w.buf.WriteByte(0xF0 | elemType)
		w.writeUvarint(uint64(count))
	}
}

func (w *thriftCompactWriter) beginListElemStruct() {
	w.stack = append(w.stack, w.lastField)
	w.lastField = 0
}

func (w *thriftCompactWriter) writeZigZag32(v int32) {
	u := uint32((v << 1) ^ (v >> 31))
	w.writeUvarint(uint64(u))
}

func (w *thriftCompactWriter) writeZigZag64(v int64) {
	u := uint64((v << 1) ^ (v >> 63))
	w.writeUvarint(u)
}

func (w *thriftCompactWriter) writeUvarint(u uint64) {
	var tmp [10]byte
	n := binary.PutUvarint(tmp[:], u)
	w.buf.Write(tmp[:n])
}

func encodeParquetDataPageHeader(numValues, byteSize int32) []byte {
	var w thriftCompactWriter
	// PageHeader:
	// 1: type (PageType = DATA_PAGE = 0)
	// 2: uncompressed_page_size
	// 3: compressed_page_size
	// 5: data_page_header (DataPageHeader)
	w.writeI32(1, parquetPageTypeDataPage)
	w.writeI32(2, byteSize)
	w.writeI32(3, byteSize)
	w.beginStruct(5)
	// DataPageHeader:
	// 1: num_values
	// 2: encoding (PLAIN = 0)
	// 3: definition_level_encoding (PLAIN = 0)
	// 4: repetition_level_encoding (PLAIN = 0)
	w.writeI32(1, numValues)
	w.writeI32(2, parquetEncodingPlain)
	w.writeI32(3, parquetEncodingPlain)
	w.writeI32(4, parquetEncodingPlain)
	w.endStruct()
	w.buf.WriteByte(thriftCTStop)
	return w.buf.Bytes()
}

func encodeParquetFileMetaData(tableName string, cols []ColumnSchema, numRows, totalByteSize int64, chunks []parquetColChunkMeta) []byte {
	var w thriftCompactWriter
	// FileMetaData:
	// 1: version (i32 = 1)
	// 2: schema (list<SchemaElement>)
	// 3: num_rows (i64)
	// 4: row_groups (list<RowGroup>)
	// 6: created_by (string)
	w.writeI32(1, 1)

	w.beginList(2, thriftCTStruct, len(cols)+1)
	// Root SchemaElement
	w.beginListElemStruct()
	rootName := tableName
	if rootName == "" {
		rootName = "schema"
	}
	w.writeString(4, rootName)
	w.writeI32(5, int32(len(cols)))
	w.endStruct()

	for _, col := range cols {
		physType, _ := toParquetPhysicalType(col.Type)
		w.beginListElemStruct()
		w.writeI32(1, physType)
		w.writeI32(3, parquetRepetitionRequired)
		w.writeString(4, col.Name)
		if col.Type == ColumnTypeByteArray {
			w.writeI32(6, parquetConvertedTypeUTF8)
		}
		w.endStruct()
	}

	w.writeI64(3, numRows)

	// 1 RowGroup
	w.beginList(4, thriftCTStruct, 1)
	w.beginListElemStruct()
	// RowGroup:
	// 1: columns (list<ColumnChunk>)
	// 2: total_byte_size (i64)
	// 3: num_rows (i64)
	w.beginList(1, thriftCTStruct, len(chunks))
	for _, ch := range chunks {
		w.beginListElemStruct()
		// ColumnChunk:
		// 2: file_offset (i64)
		// 3: meta_data (ColumnMetaData)
		w.writeI64(2, ch.dataOffset)
		w.beginStruct(3)
		// ColumnMetaData:
		// 1: type (i32)
		// 2: encodings (list<i32>)
		// 3: path_in_schema (list<string>)
		// 4: codec (i32 = UNCOMPRESSED = 0)
		// 5: num_values (i64)
		// 6: total_uncompressed_size (i64)
		// 7: total_compressed_size (i64)
		// 9: data_page_offset (i64)
		w.writeI32(1, ch.physType)
		w.beginList(2, thriftCTI32, 1)
		w.writeZigZag32(parquetEncodingPlain)
		w.beginList(3, thriftCTBinary, 1)
		w.writeUvarint(uint64(len(ch.name)))
		w.buf.WriteString(ch.name)
		w.writeI32(4, parquetCodecUncompressed)
		w.writeI64(5, ch.numValues)
		w.writeI64(6, ch.totalSize)
		w.writeI64(7, ch.totalSize)
		w.writeI64(9, ch.dataOffset)
		w.endStruct()
		w.endStruct()
	}
	w.writeI64(2, totalByteSize)
	w.writeI64(3, numRows)
	w.endStruct()

	w.writeString(6, "github.com/tmc/lib/nvidia/x/cuptiactivity")
	w.buf.WriteByte(thriftCTStop)
	return w.buf.Bytes()
}

type thriftCompactReader struct {
	data      []byte
	pos       int
	lastField int16
	stack     []int16
}

func (r *thriftCompactReader) beginStruct() {
	r.stack = append(r.stack, r.lastField)
	r.lastField = 0
}

func (r *thriftCompactReader) endStruct() {
	if len(r.stack) > 0 {
		r.lastField = r.stack[len(r.stack)-1]
		r.stack = r.stack[:len(r.stack)-1]
	}
}

func (r *thriftCompactReader) nextField() (fieldID int16, ctype byte, err error) {
	if r.pos >= len(r.data) {
		return 0, 0, io.ErrUnexpectedEOF
	}
	b := r.data[r.pos]
	r.pos++
	if b == thriftCTStop {
		return 0, thriftCTStop, nil
	}
	delta := int16(b >> 4)
	ctype = b & 0x0F
	if delta == 0 {
		v, err := r.readZigZag32()
		if err != nil {
			return 0, 0, err
		}
		fieldID = int16(v)
	} else {
		fieldID = r.lastField + delta
	}
	r.lastField = fieldID
	return fieldID, ctype, nil
}

func (r *thriftCompactReader) readUvarint() (uint64, error) {
	if r.pos >= len(r.data) {
		return 0, io.ErrUnexpectedEOF
	}
	u, n := binary.Uvarint(r.data[r.pos:])
	if n <= 0 {
		return 0, fmt.Errorf("%w: bad varint", ErrInvalidParquet)
	}
	r.pos += n
	return u, nil
}

func (r *thriftCompactReader) readZigZag32() (int32, error) {
	u, err := r.readUvarint()
	if err != nil {
		return 0, err
	}
	u32 := uint32(u)
	return int32((u32 >> 1) ^ uint32(-int32(u32&1))), nil
}

func (r *thriftCompactReader) readZigZag64() (int64, error) {
	u, err := r.readUvarint()
	if err != nil {
		return 0, err
	}
	return int64((u >> 1) ^ uint64(-int64(u&1))), nil
}

func (r *thriftCompactReader) readString() (string, error) {
	n, err := r.readUvarint()
	if err != nil {
		return "", err
	}
	if uint64(len(r.data)-r.pos) < n {
		return "", io.ErrUnexpectedEOF
	}
	s := string(r.data[r.pos : r.pos+int(n)])
	r.pos += int(n)
	return s, nil
}

func (r *thriftCompactReader) readListHeader() (elemType byte, count int, err error) {
	if r.pos >= len(r.data) {
		return 0, 0, io.ErrUnexpectedEOF
	}
	b := r.data[r.pos]
	r.pos++
	elemType = b & 0x0F
	hi := int(b >> 4)
	if hi < 15 {
		return elemType, hi, nil
	}
	u, err := r.readUvarint()
	if err != nil {
		return 0, 0, err
	}
	return elemType, int(u), nil
}

func (r *thriftCompactReader) skipValue(ctype byte) error {
	switch ctype {
	case 0x01, 0x02: // boolean true/false encoded in header
		return nil
	case 0x03: // byte
		if r.pos >= len(r.data) {
			return io.ErrUnexpectedEOF
		}
		r.pos++
		return nil
	case 0x04, thriftCTI32, thriftCTI64:
		_, err := r.readUvarint()
		return err
	case 0x07: // double (8 bytes)
		if r.pos+8 > len(r.data) {
			return io.ErrUnexpectedEOF
		}
		r.pos += 8
		return nil
	case thriftCTBinary:
		_, err := r.readString()
		return err
	case thriftCTList, 0x0A: // list/set
		et, n, err := r.readListHeader()
		if err != nil {
			return err
		}
		for i := 0; i < n; i++ {
			if err := r.skipValue(et); err != nil {
				return err
			}
		}
		return nil
	case thriftCTStruct:
		r.beginStruct()
		defer r.endStruct()
		for {
			_, ct, err := r.nextField()
			if err != nil {
				return err
			}
			if ct == thriftCTStop {
				return nil
			}
			if err := r.skipValue(ct); err != nil {
				return err
			}
		}
	default:
		return fmt.Errorf("%w: unknown thrift compact type 0x%x", ErrInvalidParquet, ctype)
	}
}

func decodeParquetDataPageHeader(chunk []byte) (numValues int32, payload []byte, err error) {
	r := thriftCompactReader{data: chunk}
	var uncompSize, compSize int32
	for {
		fid, ct, err := r.nextField()
		if err != nil {
			return 0, nil, err
		}
		if ct == thriftCTStop {
			break
		}
		switch {
		case fid == 2 && ct == thriftCTI32:
			uncompSize, err = r.readZigZag32()
		case fid == 3 && ct == thriftCTI32:
			compSize, err = r.readZigZag32()
		case fid == 5 && ct == thriftCTStruct:
			r.beginStruct()
			for {
				dfid, dct, derr := r.nextField()
				if derr != nil {
					return 0, nil, derr
				}
				if dct == thriftCTStop {
					break
				}
				if dfid == 1 && dct == thriftCTI32 {
					numValues, err = r.readZigZag32()
				} else {
					err = r.skipValue(dct)
				}
				if err != nil {
					return 0, nil, err
				}
			}
			r.endStruct()
		default:
			err = r.skipValue(ct)
		}
		if err != nil {
			return 0, nil, err
		}
	}
	if compSize < 0 || uncompSize != compSize || r.pos+int(compSize) > len(chunk) {
		return 0, nil, fmt.Errorf("invalid page payload size %d (remaining %d)", compSize, len(chunk)-r.pos)
	}
	return numValues, chunk[r.pos : r.pos+int(compSize)], nil
}

func decodeParquetFileMetaData(footer []byte) (tableName string, cols []ColumnSchema, numRows int64, chunks []parquetColChunkMeta, err error) {
	r := thriftCompactReader{data: footer}
	for {
		fid, ct, err := r.nextField()
		if err != nil {
			return "", nil, 0, nil, err
		}
		if ct == thriftCTStop {
			break
		}
		switch {
		case fid == 2 && ct == thriftCTList:
			et, count, err := r.readListHeader()
			if err != nil || et != thriftCTStruct || count < 1 {
				return "", nil, 0, nil, fmt.Errorf("%w: invalid schema list", ErrInvalidParquet)
			}
			for i := 0; i < count; i++ {
				r.beginStruct()
				var elemName string
				var elemType int32 = -1
				var convertedType int32 = -1
				for {
					sfid, sct, serr := r.nextField()
					if serr != nil {
						return "", nil, 0, nil, serr
					}
					if sct == thriftCTStop {
						break
					}
					switch {
					case sfid == 1 && sct == thriftCTI32:
						elemType, err = r.readZigZag32()
					case sfid == 4 && sct == thriftCTBinary:
						elemName, err = r.readString()
					case sfid == 6 && sct == thriftCTI32:
						convertedType, err = r.readZigZag32()
					default:
						err = r.skipValue(sct)
					}
					if err != nil {
						return "", nil, 0, nil, err
					}
				}
				r.endStruct()
				if i == 0 {
					tableName = elemName
				} else {
					colType, err := fromParquetPhysicalType(elemType)
					if err != nil {
						return "", nil, 0, nil, err
					}
					var logical string
					if convertedType == parquetConvertedTypeUTF8 && colType == ColumnTypeByteArray {
						logical = "UTF8"
					}
					cols = append(cols, ColumnSchema{Name: elemName, Type: colType, LogicalType: logical})
				}
			}
		case fid == 3 && ct == thriftCTI64:
			numRows, err = r.readZigZag64()
		case fid == 4 && ct == thriftCTList:
			et, rgCount, err := r.readListHeader()
			if err != nil || et != thriftCTStruct {
				return "", nil, 0, nil, fmt.Errorf("%w: invalid row_groups list", ErrInvalidParquet)
			}
			for rg := 0; rg < rgCount; rg++ {
				r.beginStruct()
				for {
					rgfid, rgct, rgerr := r.nextField()
					if rgerr != nil {
						return "", nil, 0, nil, rgerr
					}
					if rgct == thriftCTStop {
						break
					}
					if rgfid == 1 && rgct == thriftCTList {
						cet, colCount, cerr := r.readListHeader()
						if cerr != nil || cet != thriftCTStruct {
							return "", nil, 0, nil, fmt.Errorf("%w: invalid columns list", ErrInvalidParquet)
						}
						for c := 0; c < colCount; c++ {
							ch, cerr := decodeParquetColumnChunk(&r)
							if cerr != nil {
								return "", nil, 0, nil, cerr
							}
							chunks = append(chunks, ch)
						}
					} else {
						if err := r.skipValue(rgct); err != nil {
							return "", nil, 0, nil, err
						}
					}
				}
				r.endStruct()
			}
		default:
			err = r.skipValue(ct)
		}
		if err != nil {
			return "", nil, 0, nil, err
		}
	}
	return tableName, cols, numRows, chunks, nil
}

func decodeParquetColumnChunk(r *thriftCompactReader) (parquetColChunkMeta, error) {
	r.beginStruct()
	defer r.endStruct()
	var meta parquetColChunkMeta
	for {
		fid, ct, err := r.nextField()
		if err != nil {
			return meta, err
		}
		if ct == thriftCTStop {
			break
		}
		switch {
		case fid == 2 && ct == thriftCTI64:
			meta.dataOffset, err = r.readZigZag64()
		case fid == 3 && ct == thriftCTStruct:
			r.beginStruct()
			for {
				mfid, mct, merr := r.nextField()
				if merr != nil {
					return meta, merr
				}
				if mct == thriftCTStop {
					break
				}
				switch {
				case mfid == 1 && mct == thriftCTI32:
					meta.physType, err = r.readZigZag32()
				case mfid == 3 && mct == thriftCTList:
					et, n, lerr := r.readListHeader()
					if lerr != nil || et != thriftCTBinary {
						return meta, fmt.Errorf("%w: invalid path_in_schema", ErrInvalidParquet)
					}
					for i := 0; i < n; i++ {
						s, serr := r.readString()
						if serr != nil {
							return meta, serr
						}
						meta.name = s
					}
				case mfid == 5 && mct == thriftCTI64:
					meta.numValues, err = r.readZigZag64()
				case mfid == 7 && mct == thriftCTI64:
					meta.totalSize, err = r.readZigZag64()
				case mfid == 9 && mct == thriftCTI64:
					meta.dataOffset, err = r.readZigZag64()
				default:
					err = r.skipValue(mct)
				}
				if err != nil {
					return meta, err
				}
			}
			r.endStruct()
		default:
			err = r.skipValue(ct)
		}
		if err != nil {
			return meta, err
		}
	}
	return meta, nil
}

// TableFormat selects the flat relational table export format.
type TableFormat string

const (
	TableFormatCSV     TableFormat = "csv"
	TableFormatParquet TableFormat = "parquet"
	TableFormatBoth    TableFormat = "both"
)

// ExportTablesDir writes all 6 NvTraceTableSchema.h tables from j into dir in
// CSV, Parquet, or both formats, returning the verified TableBundle.
func ExportTablesDir(dir string, j ActivityJournal, format TableFormat) (*TableBundle, error) {
	bundle, err := BuildTableBundle(j)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	for _, name := range AllTraceTables() {
		tbl := bundle.Tables[name]
		if format == TableFormatCSV || format == TableFormatBoth || format == "" {
			f, err := os.Create(filepath.Join(dir, name+".csv"))
			if err != nil {
				return nil, err
			}
			err = WriteTableCSV(f, tbl)
			closeErr := f.Close()
			if err != nil {
				return nil, err
			}
			if closeErr != nil {
				return nil, closeErr
			}
		}
		if format == TableFormatParquet || format == TableFormatBoth {
			f, err := os.Create(filepath.Join(dir, name+".parquet"))
			if err != nil {
				return nil, err
			}
			err = WriteTableParquet(f, tbl)
			closeErr := f.Close()
			if err != nil {
				return nil, err
			}
			if closeErr != nil {
				return nil, closeErr
			}
		}
	}
	return bundle, nil
}
