package obsprofcore_test

import (
	"bytes"
	"encoding/binary"
	"fmt"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func Example_capture() {
	// Construct a minimal in-memory capture with code roles.
	fn := &profile.Function{ID: 1, Name: "vectorAdd", Filename: "kernels.cu"}
	loc := &profile.Location{ID: 1, Line: []profile.Line{{Function: fn, Line: 1}}}
	p := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}},
		Sample:     []*profile.Sample{{Location: []*profile.Location{loc}, Value: []int64{1000}}},
		Location:   []*profile.Location{loc},
		Function:   []*profile.Function{fn},
	}

	cap := &obsprofcore.Capture{
		Profile: p,
		Code: obsprofcore.CodeFiles{
			Source: "kernels.cu",
			PTX:    "kernels.ptx",
			CUBIN:  "kernels.cubin",
			SASS:   "kernels.sass",
		},
		Files: map[string][]byte{
			"kernels.cu":    []byte("__global__ void vectorAdd() {}\n"),
			"kernels.ptx":   []byte("// PTX\n"),
			"kernels.cubin": []byte("\x7fELF\x02\x01\x01\x00"), // Minimal bytes
			"kernels.sass":  []byte("// SASS\n"),
		},
	}

	// Write capture to a single pprof byte stream.
	var buf bytes.Buffer
	err := obsprofcore.Write(&buf, cap)
	fmt.Printf("write: %v\n", err == nil)

	// Read capture back from the pprof stream.
	readCap, err := obsprofcore.Read(&buf)
	fmt.Printf("read: %v, files: %d\n", err == nil, len(readCap.Files))

	// Output:
	// write: true
	// read: true, files: 4
}

func ExampleAttachKernelLabels() {
	labels := make(map[string][]string)
	rec := obsprofcore.ActivityRecord{
		Subtype:             "kernel",
		Name:                "vectorAdd",
		GridDim:             [3]uint32{256, 1, 1},
		BlockDim:            [3]uint32{64, 1, 1},
		RegistersPerThread:  32,
		DynamicSharedMemory: 1024,
	}
	obsprofcore.AttachKernelLabels(labels, rec)

	fmt.Println("grid:", labels["grid"][0])
	fmt.Println("block:", labels["block"][0])
	fmt.Println("registers:", labels["registers"][0])
	fmt.Println("smem:", labels["smem"][0])

	// Output:
	// grid: 256,1,1
	// block: 64,1,1
	// registers: 32
	// smem: 1024
}

func ExampleBuildActivityProfile() {
	activities := []obsprofcore.ActivityRecord{
		{
			Subtype:             "kernel",
			Name:                "vectorAdd",
			Valid:               true,
			Start:               1000,
			End:                 2000,
			GridDim:             [3]uint32{128, 1, 1},
			BlockDim:            [3]uint32{32, 1, 1},
			RegistersPerThread:  16,
			DynamicSharedMemory: 256,
		},
	}
	p := obsprofcore.BuildActivityProfile("session-1", 1234, activities, nil)
	fmt.Println("samples:", len(p.Sample))
	fmt.Println("grid:", p.Sample[0].Label["grid"][0])

	// Output:
	// samples: 1
	// grid: 128,1,1
}

func ExampleExportJoinedFoldedStacks() {
	var buf bytes.Buffer
	joins := []obsprofcore.CorrelationJoin{
		{
			KernelName:  "fused_gemm",
			Callstack:   []string{"main", "runForward"},
			DeviceStart: 1000,
			DeviceEnd:   3000,
		},
	}
	_ = obsprofcore.ExportJoinedFoldedStacks(&buf, joins)
	fmt.Print(buf.String())

	// Output:
	// main;runForward;[GPU]fused_gemm 2000
}

func ExampleCorrelationTracker_ReadCaptureExternalStackTable() {
	cap := &obsprofcore.Capture{}
	if err := cap.AttachExternalStackTable(); err != nil {
		fmt.Println("attach failed")
		return
	}
	tracker := obsprofcore.NewCorrelationTracker()
	err := tracker.ReadCaptureExternalStackTable(cap)
	fmt.Println("read:", err == nil, "losses:", tracker.ExternalStackLosses())

	// Output:
	// read: true losses: 0
}

func ExampleKernelArgs_Param() {
	size4, size8 := uint64(4), uint64(8)
	off0, off8 := uint64(0), uint64(8)
	a := obsprofcore.KernelArgs{
		Path: "params",
		Hex:  "0004000000000000" + "8967452301000000",
		Params: []obsprofcore.KernelParam{
			{Index: 0, Offset: &off0, Size: &size4},
			{Index: 1, Offset: &off8, Size: &size8},
			{Index: 2, Absent: "param_info_error"},
		},
	}
	m, _ := a.Param(0)
	big, _ := a.Param(1)
	fmt.Println("M:", binary.LittleEndian.Uint32(m))
	fmt.Printf("big: %#x\n", binary.LittleEndian.Uint64(big))
	_, err := a.Param(2)
	fmt.Println(err)

	// Output:
	// M: 1024
	// big: 0x123456789
	// parameter 2: absent (param_info_error)
}
