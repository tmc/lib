package nvrtc

import (
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"slices"
	"testing"
)

// TestSplitCompileFlagsMaxRegisters checks where a register limit goes: to NVRTC
// when it generates CUBIN, and to the driver JIT options when it emits PTX.
func TestSplitCompileFlagsMaxRegisters(t *testing.T) {
	tests := []struct {
		name        string
		opts        []Option
		wantSource  []string
		wantOffline []string
		wantJIT     uint32
	}{
		{
			name:       "physical arch",
			opts:       []Option{WithPhysicalArch(8, 9), WithMaxRegisters(64)},
			wantSource: []string{"--gpu-architecture=sm_89", "--maxrregcount=64"},
			wantJIT:    64,
		},
		{
			name:       "OutputCUBIN",
			opts:       []Option{WithOutput(OutputCUBIN), WithPhysicalArchTarget("sm_121a"), WithMaxRegisters(32)},
			wantSource: []string{"--gpu-architecture=sm_121a", "--maxrregcount=32"},
			wantJIT:    32,
		},
		{
			name:        "physical arch keeps other offline flags offline",
			opts:        []Option{WithPhysicalArch(8, 9), WithFlag("-maxrregcount=40"), WithOptimizationLevel(3)},
			wantSource:  []string{"--gpu-architecture=sm_89", "-maxrregcount=40"},
			wantOffline: []string{"-O3"},
			wantJIT:     40,
		},
		{
			name:        "virtual arch",
			opts:        []Option{WithArch(8, 9), WithMaxRegisters(64)},
			wantSource:  []string{"--gpu-architecture=compute_89"},
			wantOffline: []string{"--maxrregcount=64"},
			wantJIT:     64,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var cfg options
			for _, o := range tt.opts {
				o(&cfg)
			}
			if cfg.err != nil {
				t.Fatal(cfg.err)
			}
			src, off, jit, err := splitCompileFlags(cfg.flags)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(src, tt.wantSource) {
				t.Errorf("source flags = %q, want %q", src, tt.wantSource)
			}
			if !slices.Equal(off, tt.wantOffline) {
				t.Errorf("offline flags = %q, want %q", off, tt.wantOffline)
			}
			if jit.MaxRegisters != tt.wantJIT {
				t.Errorf("JIT MaxRegisters = %d, want %d", jit.MaxRegisters, tt.wantJIT)
			}
		})
	}
}

// TestSplitCompileFlagsOptimizationLevel checks that a ptxas optimization
// level NVRTC cannot apply to CUBIN is refused rather than dropped.
func TestSplitCompileFlagsOptimizationLevel(t *testing.T) {
	tests := []struct {
		name    string
		opts    []Option
		wantErr bool
	}{
		{"physical O0", []Option{WithPhysicalArch(8, 9), WithOptimizationLevel(0)}, true},
		{"physical O2", []Option{WithPhysicalArch(8, 9), WithOptimizationLevel(2)}, true},
		{"OutputCUBIN O1", []Option{WithOutput(OutputCUBIN), WithPhysicalArchTarget("sm_90a"), WithFlag("-O1")}, true},
		{"physical O3", []Option{WithPhysicalArch(8, 9), WithOptimizationLevel(3)}, false},
		{"virtual O0", []Option{WithArch(8, 9), WithOptimizationLevel(0)}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var cfg options
			for _, o := range tt.opts {
				o(&cfg)
			}
			if cfg.err != nil {
				t.Fatal(cfg.err)
			}
			_, _, jit, err := splitCompileFlags(cfg.flags)
			if (err != nil) != tt.wantErr {
				t.Fatalf("splitCompileFlags: err = %v, wantErr %v", err, tt.wantErr)
			}
			if err == nil && !jit.OptLevelSet {
				t.Error("JIT OptLevel not set")
			}
		})
	}
}

// TestMaxRegistersReachNVRTC compiles CUBIN with WithMaxRegisters on whatever
// NVRTC is installed and checks that NVRTC was given the limit. Before the
// limit was passed for CUBIN output, it reached only the JIT options, which a
// CUBIN load never uses.
func TestMaxRegistersReachNVRTC(t *testing.T) {
	if err := rawnvrtc.Load(""); err != nil {
		t.Skipf("no NVRTC: %v", err)
	}
	cm, err := Compile(`extern "C" __global__ void k(float* p) { p[0] = 1; }`,
		WithPhysicalArch(8, 0), WithMaxRegisters(32), WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	if len(cm.CUBIN()) == 0 {
		t.Fatal("no CUBIN")
	}
	opts, ok := cm.CompilerOptions()
	if !ok || !slices.Contains(opts, "--maxrregcount=32") {
		t.Errorf("CompilerOptions = %q, %v; want --maxrregcount=32 passed to NVRTC", opts, ok)
	}
}
