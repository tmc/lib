package cuptiactivity

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

func sampleActivityJournalForTableExport() ActivityJournal {
	return ActivityJournal{
		Records: []Record{
			{
				Kind:                  cupti.ActivityKindConcurrentKernel,
				Name:                  "flash_attn_fwd_kernel",
				Start:                 1000,
				End:                   5000,
				Queued:                800,
				Submitted:             900,
				DeviceID:              0,
				ContextID:             1,
				StreamID:              7,
				CorrelationID:         101,
				RuntimeCorrelationID:  201,
				Grid:                  [3]int32{128, 1, 1},
				Block:                 [3]int32{256, 1, 1},
				RegistersPerThread:    64,
				StaticSharedMemory:    16384,
				DynamicSharedMemory:   32768,
				LocalMemoryPerThread:  0,
				LocalMemoryTotal:      0,
				GraphID:               42,
				GraphNodeID:           1001,
				SourceGraphID:         41,
				SourceGraphNodeID:     901,
				DeviceLaunched:        false,
			},
			{
				Kind:                  cupti.ActivityKindMemcpy,
				Name:                  "Memcpy HtoD",
				Start:                 500,
				End:                   950,
				DeviceID:              0,
				ContextID:             1,
				StreamID:              7,
				CorrelationID:         100,
				RuntimeCorrelationID:  200,
				Bytes:                 1048576,
				CopyKind:              1,
				SourceMemoryKind:      1,
				DestinationMemoryKind: 2,
			},
			{
				Kind:          cupti.ActivityKindMemset,
				Name:          "Memset D32",
				Start:         960,
				End:           990,
				DeviceID:      0,
				ContextID:     1,
				StreamID:      7,
				CorrelationID: 102,
				Bytes:         4096,
			},
			{
				Kind:          cupti.ActivityKindRuntime,
				Name:          "cudaLaunchKernel",
				Start:         850,
				End:           920,
				ProcessID:     12345,
				ThreadID:      67890,
				CorrelationID: 101,
				CallbackID:    211,
				ReturnValue:   0,
			},
			{
				Kind:          cupti.ActivityKindDriver,
				Name:          "cuGraphLaunch",
				Start:         840,
				End:           930,
				ProcessID:     12345,
				ThreadID:      67890,
				CorrelationID: 103,
				CallbackID:    301,
				ReturnValue:   0,
			},
			{
				Kind:              cupti.ActivityKindGraphTrace,
				Name:              "decode_step_graph",
				Start:             980,
				End:               5100,
				DeviceID:          0,
				ContextID:         1,
				StreamID:          7,
				CorrelationID:     103,
				GraphID:           42,
				GraphNodeID:       1000,
				SourceGraphID:     41,
				SourceGraphNodeID: 900,
				DeviceLaunched:    true,
			},
			{
				Kind:          cupti.ActivityKindExternalCorrelation,
				Name:          "nvtx:decode_token",
				Start:         800,
				End:           5200,
				ProcessID:     12345,
				ThreadID:      67890,
				CorrelationID: 101,
				ExternalKind:  cupti.ExternalCorrelationKind(1),
				ExternalID:    777,
			},
		},
		NVTXRanges: []NVTXRangeRecord{
			{
				StartNs:       750,
				EndNs:         5300,
				ProcessID:     12345,
				ThreadID:      67890,
				CorrelationID: 101,
				Domain:        "llama.decode",
				Category:      3,
				Name:          "layer_0_attention",
				PayloadInt64:  4096,
				ExternalID:    888,
			},
		},
		PMCounters: []PMCounterRecord{
			{
				StartNs:      1000,
				EndNs:        2000,
				DeviceID:     0,
				SampleIndex:  0,
				CounterName:  "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
				CounterValue: 84.25,
				Unit:         "%",
			},
			{
				StartNs:      2000,
				EndNs:        3000,
				DeviceID:     0,
				SampleIndex:  1,
				CounterName:  "dram__bytes.sum.per_second",
				CounterValue: 412.5e9,
				Unit:         "B/s",
			},
		},
		SystemInfo: &SystemInfo{
			Host:                   "dgx-spark-01",
			OS:                     "linux",
			Arch:                   "arm64",
			GPUIndex:               0,
			GPUName:                "NVIDIA GB10",
			UUID:                   "GPU-0b2649cd-f5c3-ee67-5b8e-b18d60595e9d",
			SMArch:                 "sm_121a",
			SMCount:                48,
			L2CacheBytes:           25165824,
			DriverVersion:          "580.173.02",
			CUDADriverVersion:      "13.0",
			CUDARuntimeVersion:     "13.4.49",
			CUDAToolkitVersion:     "13.4",
			CuBLASLtVersion:        "13.7.0.27",
			NVRTCVersion:           "13.4.59",
			CUDALibs:               map[string]string{"libcublasLt.so": "13.7.0.27", "libcuda.so": "580.173.02"},
			NVCCVersion:            "13.4.59",
			StartSMClockMHz:        2400,
			EndSMClockMHz:          2400,
			MaxSMClockMHz:          3003,
			StartPowerMW:           42000,
			EndPowerMW:             45000,
			PowerLimitMW:           140000,
			ThrottleReasonsBitmask: 0,
			HostLoadAvgStart:       [3]float64{0.42, 0.50, 0.48},
			HostLoadAvgEnd:         [3]float64{0.45, 0.51, 0.49},
			HostTopCPUProcs:        []string{"pid=12345 comm=servebench cpu=12.5%"},
			HostCPUContended:       false,
			EngineName:             "cudaprof",
			GitCommit:              "33d155c31",
			GitDirty:               false,
		},
	}
}

func TestActivityTableExportSchema(t *testing.T) {
	journal := sampleActivityJournalForTableExport()

	wantCounts := map[string]int{
		TableCUDAGPUTrace:       3, // 1 kernel + 1 memcpy + 1 memset
		TableCUDAAPITrace:       2, // 1 runtime + 1 driver
		TableCUDAGraphNodeTrace: 2, // 1 graph trace + 1 graph-launched kernel
		TableNVTXRangeTrace:     2, // 1 external correlation + 1 explicit NVTXRangeRecord
		TablePMCounterTrace:     2, // 2 PMCounterRecords
		TableSystemInfo:         1, // 1 canonical SystemInfo record
	}

	gotExpected := ExpectedTableRowCounts(journal)
	if !reflect.DeepEqual(gotExpected, wantCounts) {
		t.Fatalf("ExpectedTableRowCounts = %v, want %v", gotExpected, wantCounts)
	}

	outDir := t.TempDir()
	bundle, err := ExportTablesDir(outDir, journal, TableFormatBoth)
	if err != nil {
		t.Fatalf("ExportTablesDir failed: %v", err)
	}

	for _, tableName := range AllTraceTables() {
		wantSchema, err := TableSchema(tableName)
		if err != nil {
			t.Fatalf("TableSchema(%q): %v", tableName, err)
		}
		tbl, ok := bundle.Tables[tableName]
		if !ok || tbl == nil {
			t.Fatalf("missing table %q in bundle", tableName)
		}
		if len(tbl.Rows) != wantCounts[tableName] {
			t.Fatalf("table %q row count = %d, want %d", tableName, len(tbl.Rows), wantCounts[tableName])
		}

		// Verify CSV round-trip preserves exact column names, types, and 1:1 row values.
		csvBytes, err := os.ReadFile(filepath.Join(outDir, tableName+".csv"))
		if err != nil {
			t.Fatalf("read CSV %q: %v", tableName, err)
		}
		csvTable, err := ReadTableCSV(bytes.NewReader(csvBytes), tableName)
		if err != nil {
			t.Fatalf("ReadTableCSV(%q): %v", tableName, err)
		}
		if len(csvTable.Columns) != len(wantSchema) {
			t.Fatalf("CSV %q columns = %d, want %d", tableName, len(csvTable.Columns), len(wantSchema))
		}
		if !reflect.DeepEqual(csvTable.Rows, tbl.Rows) {
			t.Fatalf("CSV %q rows mismatch:\ngot:  %#v\nwant: %#v", tableName, csvTable.Rows, tbl.Rows)
		}

		// Verify pure-Go Parquet (PAR1) round-trip preserves magic, footer schema, column types, and 1:1 row values.
		pqBytes, err := os.ReadFile(filepath.Join(outDir, tableName+".parquet"))
		if err != nil {
			t.Fatalf("read Parquet %q: %v", tableName, err)
		}
		if len(pqBytes) < 12 || string(pqBytes[:4]) != "PAR1" || string(pqBytes[len(pqBytes)-4:]) != "PAR1" {
			t.Fatalf("Parquet %q missing PAR1 header/footer magic", tableName)
		}
		pqTable, err := ReadTableParquet(pqBytes)
		if err != nil {
			t.Fatalf("ReadTableParquet(%q): %v", tableName, err)
		}
		if pqTable.Name != tableName {
			t.Fatalf("Parquet %q root schema name = %q, want %q", tableName, pqTable.Name, tableName)
		}
		if len(pqTable.Columns) != len(wantSchema) {
			t.Fatalf("Parquet %q column count = %d, want %d", tableName, len(pqTable.Columns), len(wantSchema))
		}
		for i, wantCol := range wantSchema {
			gotCol := pqTable.Columns[i]
			if gotCol.Name != wantCol.Name || gotCol.Type != wantCol.Type {
				t.Fatalf("Parquet %q column %d = (%s,%s), want (%s,%s)",
					tableName, i, gotCol.Name, gotCol.Type, wantCol.Name, wantCol.Type)
			}
		}
		if !reflect.DeepEqual(pqTable.Rows, tbl.Rows) {
			t.Fatalf("Parquet %q rows mismatch:\ngot:  %#v\nwant: %#v", tableName, pqTable.Rows, tbl.Rows)
		}
	}

	// Mutation control: dropping 1 row in any table must fail ValidateRowConservation with ErrTableRowCountMismatch.
	for _, tableName := range AllTraceTables() {
		mutated, err := BuildTableBundle(journal)
		if err != nil {
			t.Fatalf("BuildTableBundle for mutation %q: %v", tableName, err)
		}
		tbl := mutated.Tables[tableName]
		if len(tbl.Rows) == 0 {
			t.Fatalf("expected non-empty table %q for mutation test", tableName)
		}
		tbl.Rows = tbl.Rows[:len(tbl.Rows)-1]
		err = mutated.ValidateRowConservation(journal)
		if !errors.Is(err, ErrTableRowCountMismatch) {
			t.Fatalf("table %q dropped-row mutation: ValidateRowConservation error = %v, want ErrTableRowCountMismatch", tableName, err)
		}
	}
}
