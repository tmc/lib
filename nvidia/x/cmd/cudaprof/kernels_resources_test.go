package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func known(v uint32) cudaprof.Resource { return cudaprof.Resource{Value: v, Known: true} }

func provenanceFile(arch string) []byte {
	data, err := json.Marshal(map[string]string{"arch": arch})
	if err != nil {
		panic(err)
	}
	return data
}

// TestResidentBlocks checks blocks per SM against values worked out from the
// probed sm_121 table: 48 warps, 24 blocks, 65536 registers and 102400 bytes
// of shared memory per SM.
func TestResidentBlocks(t *testing.T) {
	launch := func(regs, static, dynamic, threads cudaprof.Resource) cudaprof.Resources {
		return cudaprof.Resources{RegistersPerThread: regs, StaticSharedBytes: static, DynamicSharedBytes: dynamic, ThreadsPerBlock: threads}
	}
	varies := cudaprof.Resource{Value: 256, Known: true, Varies: true}
	var unknown cudaprof.Resource
	image := &sass.KernelResource{Name: "k", RegisterAllocation: sass.RegisterAllocationPresent, Registers: 32, StaticSharedMem: 9216}
	tests := []struct {
		name   string
		arch   string
		res    cudaprof.Resources
		image  *sass.KernelResource
		blocks int // -1: unknown
		limit  string
		basis  string
		why    string
	}{
		// 256 threads are 8 warps: 48/8 = 6 blocks. 40 registers a thread
		// are 10240 a block: 65536/10240 = 6.
		{"records", "sm_121", launch(known(40), known(0), known(0), known(256)), nil, 6, sass.LimitNone, "launch records", ""},
		// 128 registers a thread are 32768 a block of 8 warps: 2 blocks.
		{"register limited", "sm_121", launch(known(128), known(0), known(0), known(256)), nil, 2, sass.LimitRegisters, "launch records", ""},
		// Regression case B3: 512 threads are 16 warps, of which 48 warps
		// hold 3 blocks; 64 registers a thread are 32768 a block, of which
		// 65536 hold 2.
		{"64 registers 512 threads", "sm_121", launch(known(64), known(0), known(0), known(512)), nil, 2, sass.LimitRegisters, "launch records", ""},
		{"32 registers 512 threads", "sm_121", launch(known(32), known(0), known(0), known(512)), nil, 3, sass.LimitNone, "launch records", ""},
		// The image charges 9216 bytes a block and the launch adds 16384:
		// 102400/25600 = 4 blocks, under the 12 that 4 warps allow.
		{"image", "sm_121", launch(known(32), known(8192), known(16384), known(128)), image, 4, sass.LimitSharedMemory, "module image and launch records", ""},
		// The image supplies the register count the records lack.
		{"image without record registers", "sm_121", launch(unknown, unknown, known(16384), known(128)), image, 4, sass.LimitSharedMemory, "module image and launch records", ""},
		{"shared memory without image", "sm_121", launch(known(32), known(8192), known(0), known(128)), nil, -1, "", "", "in the module image"},
		{"dynamic shared memory without image", "sm_121", launch(known(32), known(0), known(4096), known(128)), nil, -1, "", "", "in the module image"},
		{"no registers", "sm_121", launch(unknown, known(0), known(0), known(256)), nil, -1, "", "", "registers per thread unknown"},
		{"no static", "sm_121", launch(known(32), unknown, known(0), known(256)), nil, -1, "", "", "static shared memory unknown"},
		{"no threads", "sm_121", launch(known(32), known(0), known(0), unknown), nil, -1, "", "", "threads per block unknown"},
		{"threads vary", "sm_121", launch(known(32), known(0), known(0), varies), nil, -1, "", "", "threads per block varies across launches"},
		{"no dynamic", "sm_121", launch(known(32), known(0), unknown, known(256)), nil, -1, "", "", "dynamic shared memory unknown"},
		{"no arch", "", launch(known(40), known(0), known(0), known(256)), nil, -1, "", "", "no device architecture"},
		// sm_103's table is hand-entered: no device has confirmed it.
		{"unprobed arch", "sm_103", launch(known(40), known(0), known(0), known(256)), nil, -1, "", "", "has not been probed"},
		{"unknown arch", "sm_999", launch(known(40), known(0), known(0), known(256)), nil, -1, "", "", "sm_999"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := &resourceResolver{arch: tt.arch}
			out := KernelResources{Resources: tt.res}
			why := r.blocks(&out, "k", tt.image)
			if tt.blocks < 0 {
				if out.BlocksPerSM != nil || out.BlocksPerSMBasis != "" {
					t.Errorf("blocks = %v (basis %q), want unknown", out.BlocksPerSM, out.BlocksPerSMBasis)
				}
				if why == "" || !strings.Contains(why, tt.why) {
					t.Errorf("reason = %q, want one containing %q", why, tt.why)
				}
				if got := out.blocksCell(); got != "unknown" {
					t.Errorf("cell = %q, want unknown", got)
				}
				return
			}
			if why != "" || out.BlocksPerSM == nil {
				t.Fatalf("blocks unknown: %s", why)
			}
			if *out.BlocksPerSM != tt.blocks || out.BlocksPerSMLimit != tt.limit || out.BlocksPerSMBasis != tt.basis {
				t.Errorf("blocks = %d limited by %q, basis %q; want %d, %q, %q", *out.BlocksPerSM, out.BlocksPerSMLimit, out.BlocksPerSMBasis, tt.blocks, tt.limit, tt.basis)
			}
		})
	}
}

func TestCaptureArch(t *testing.T) {
	for _, tt := range []struct{ prov, want string }{
		{`{"arch":"sm_121"}`, "sm_121"},
		{`{"compute_capability":"12.1"}`, "sm_121"},
		{`{"compute_capability":"10.3","arch":"aarch64"}`, "sm_103"},
		{`{"compute_capability":"12"}`, ""},
		{`{}`, ""},
		{`not json`, ""},
	} {
		cap := &cudaprof.Capture{Files: map[string][]byte{"capture-provenance.json": []byte(tt.prov)}}
		if got := captureArch(cap); got != tt.want {
			t.Errorf("captureArch(%s) = %q, want %q", tt.prov, got, tt.want)
		}
	}
	if got := captureArch(&cudaprof.Capture{}); got != "" {
		t.Errorf("no provenance: %q", got)
	}
}

// TestResolveModule checks that a kernel's module and source hashes come
// from the module its launches name, and are unknown when that is ambiguous.
func TestResolveModule(t *testing.T) {
	cubin, err := os.ReadFile(filepath.Join("testdata", "kernels.cubin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	source, err := os.ReadFile(filepath.Join("testdata", "kernels.cu"))
	if err != nil {
		t.Fatal(err)
	}
	code := cudaprof.CodeFiles{Source: "kernels.cu", CUBIN: "kernels.cubin"}
	files := map[string][]byte{"kernels.cu": source, "kernels.cubin": cubin, "capture-provenance.json": provenanceFile("sm_121")}
	launches := cudaprof.Resources{RegistersPerThread: known(8), StaticSharedBytes: known(0), DynamicSharedBytes: known(0), ThreadsPerBlock: known(32)}
	id := func(name string, module uint32) *kernelIdentity {
		return &kernelIdentity{names: map[string]bool{name: true}, modules: map[uint32]bool{module: true}}
	}
	tests := []struct {
		name       string
		cap        *cudaprof.Capture
		id         *kernelIdentity
		wantModule string
		wantSource string
	}{
		{"single module by symbol", &cudaprof.Capture{Files: files, Code: code}, id("compute", 0), sha256Hex(cubin), sha256Hex(source)},
		{"driver id", &cudaprof.Capture{Files: files, Modules: []cudaprof.Module{{ID: "m1", DriverID: 7, ImageSHA256: "aa", Code: code}, {ID: "m2", DriverID: 8, ImageSHA256: "bb"}}}, id("compute", 7), "aa", sha256Hex(source)},
		{"driver id without image", &cudaprof.Capture{Files: files, Modules: []cudaprof.Module{{ID: "m2", DriverID: 8, ImageSHA256: "bb"}}}, id("anything", 8), "bb", ""},
		{"driver id reused", &cudaprof.Capture{Files: files, Modules: []cudaprof.Module{{ID: "m1", DriverID: 7, ImageSHA256: "aa", Code: code}, {ID: "m2", DriverID: 7, ImageSHA256: "bb"}}}, id("compute", 7), "", ""},
		{"symbol in two modules", &cudaprof.Capture{Files: files, Modules: []cudaprof.Module{{ID: "m1", ImageSHA256: "aa", Code: code}, {ID: "m2", ImageSHA256: "bb", Code: code}}}, id("compute", 0), "", ""},
		{"symbol in no module", &cudaprof.Capture{Files: files, Code: code}, id("absent", 0), "", ""},
		{"same symbol from two modules", &cudaprof.Capture{Files: files, Code: code}, &kernelIdentity{names: map[string]bool{"compute": true}, modules: map[uint32]bool{7: true, 8: true}}, "", ""},
		{"different symbols", &cudaprof.Capture{Files: files, Code: code}, &kernelIdentity{names: map[string]bool{"compute": true, "compute2": true}, modules: map[uint32]bool{0: true}}, "", ""},
		{"numbered launch with legacy image", &cudaprof.Capture{Files: files, Code: code}, id("compute", 7), sha256Hex(cubin), sha256Hex(source)},
		{"top-level alias of conflicting module", &cudaprof.Capture{Files: files, Code: code, Modules: []cudaprof.Module{{ID: "m8", DriverID: 8, Code: code}}}, id("compute", 7), "", ""},
		{"unnumbered alias of conflicting module", &cudaprof.Capture{Files: files, Modules: []cudaprof.Module{{ID: "m8", DriverID: 8, Code: code}, {ID: "legacy", Code: code}}}, id("compute", 7), "", ""},
		{"unrelated numbered module with legacy image", &cudaprof.Capture{Files: files, Code: code, Modules: []cudaprof.Module{{ID: "m8", DriverID: 8, Code: cudaprof.CodeFiles{CUBIN: "other.cubin"}}}}, id("compute", 7), sha256Hex(cubin), sha256Hex(source)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := newResourceResolver(tt.cap, captureArch(tt.cap), nil).resolve(launches, tt.id)
			if got.ModuleSHA256 != tt.wantModule || got.SourceSHA256 != tt.wantSource {
				t.Errorf("module %q source %q, want %q and %q", got.ModuleSHA256, got.SourceSHA256, tt.wantModule, tt.wantSource)
			}
		})
	}
	// The test image carries no register count for compute, so its blocks
	// per SM are unknown rather than computed from the record's.
	got := newResourceResolver(&cudaprof.Capture{Files: files, Code: code}, "", nil).resolve(launches, id("compute", 0))
	if got.BlocksPerSM != nil || got.BlocksPerSMUnknown == "" {
		t.Errorf("image without a register count: blocks = %v, reason %q", got.BlocksPerSM, got.BlocksPerSMUnknown)
	}
}

func TestCensus(t *testing.T) {
	const text = `{"toolkit":"Cuda compilation tools, release 13.5","image":"x"}
{"unit":"attn/decode","arch":"sm_121a","source_sha256":"aaaa","ptxas":["ptxas info    : 0 bytes gmem","ptxas info    : Compiling entry function 'Decode' for 'sm_121a'","ptxas info    : Function properties for Decode","    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads","ptxas info    : Used 40 registers, used 1 barriers"]}
{"unit":"attn/decode","arch":"sm_100a","source_sha256":"aaaa","ptxas":["ptxas info    : 0 bytes gmem","ptxas info    : Compiling entry function 'Decode' for 'sm_100a'","ptxas info    : Function properties for Decode","    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads","ptxas info    : Used 32 registers, used 1 barriers"]}
{"unit":"a/twice","arch":"sm_121","source_sha256":"bbbb","ptxas":["ptxas info    : 0 bytes gmem","ptxas info    : Compiling entry function 'Twice' for 'sm_121'","ptxas info    : Function properties for Twice","    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads","ptxas info    : Used 16 registers, used 0 barriers"]}
{"unit":"b/twice","arch":"sm_121","source_sha256":"cccc","ptxas":["ptxas info    : 0 bytes gmem","ptxas info    : Compiling entry function 'Twice' for 'sm_121'","ptxas info    : Function properties for Twice","    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads","ptxas info    : Used 24 registers, used 0 barriers"]}
`
	path := filepath.Join(t.TempDir(), "census.jsonl")
	if err := os.WriteFile(path, []byte(text), 0o666); err != nil {
		t.Fatal(err)
	}
	census, err := readCensus(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name, arch string
		want       censusEntry
		ok         bool
	}{
		{"Decode", "sm_121", censusEntry{unit: "attn/decode", arch: "sm_121a", source: "aaaa", registers: 40}, true},
		{"Decode", "sm_100", censusEntry{unit: "attn/decode", arch: "sm_100a", source: "aaaa", registers: 32}, true},
		{"Decode", "sm_90", censusEntry{}, false},
		{"Decode", "", censusEntry{}, false},
		{"Twice", "sm_121", censusEntry{}, false}, // two units disagree
		{"Absent", "sm_121", censusEntry{}, false},
	} {
		if got, ok := census.lookup(tt.name, tt.arch); got != tt.want || ok != tt.ok {
			t.Errorf("lookup(%s, %s) = %+v, %v, want %+v, %v", tt.name, tt.arch, got, ok, tt.want, tt.ok)
		}
	}

	// A census fills in registers and a source hash the capture lacks,
	// says so, and never overrides a launch record.
	cap := &cudaprof.Capture{Files: map[string][]byte{"capture-provenance.json": provenanceFile("sm_121")}}
	id := &kernelIdentity{names: map[string]bool{"Decode": true}, modules: map[uint32]bool{0: true}}
	none := cudaprof.Resources{StaticSharedBytes: known(0), DynamicSharedBytes: known(0), ThreadsPerBlock: known(256)}
	got := newResourceResolver(cap, "sm_121", census).resolve(none, id)
	if got.RegistersPerThread != known(40) || got.RegistersBasis != "census" || got.SourceSHA256 != "aaaa" || got.SourceBasis != "census attn/decode" {
		t.Errorf("census resolve = %+v", got)
	}
	if got.BlocksPerSM == nil || *got.BlocksPerSM != 6 {
		t.Errorf("blocks from census registers = %v, want 6", got.BlocksPerSM)
	}
	recorded := none
	recorded.RegistersPerThread = known(48)
	got = newResourceResolver(cap, "sm_121", census).resolve(recorded, id)
	if got.RegistersPerThread != known(48) || got.RegistersBasis != "launch records" {
		t.Errorf("launch record overridden: %+v", got)
	}
	got = newResourceResolver(cap, "sm_121", nil).resolve(none, id)
	if got.RegistersPerThread.Known || got.SourceSHA256 != "" || got.BlocksPerSM != nil {
		t.Errorf("without a census: %+v", got)
	}
	id.modules = map[uint32]bool{7: true, 8: true}
	got = newResourceResolver(cap, "sm_121", census).resolve(none, id)
	if got.RegistersPerThread.Known || got.SourceSHA256 != "" || got.BlocksPerSM != nil {
		t.Errorf("census resolved a row spanning two modules: %+v", got)
	}

	if _, err := readCensus(filepath.Join(t.TempDir(), "absent")); err == nil {
		t.Error("absent census: no error")
	}
	bad := filepath.Join(t.TempDir(), "bad.jsonl")
	if err := os.WriteFile(bad, []byte("{not json\n"), 0o666); err != nil {
		t.Fatal(err)
	}
	if _, err := readCensus(bad); err == nil || !strings.Contains(err.Error(), "bad.jsonl:1") {
		t.Errorf("bad census: error = %v", err)
	}
}

// TestCensusFile reads the tree's own census, so a format change there
// fails here rather than leaving -census reading nothing.
func TestCensusFile(t *testing.T) {
	census, err := readCensus(filepath.Join("..", "..", "compile", "budget", "testdata", "census.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	e, ok := census.lookup("CausalFlashAttentionDecode", "sm_121")
	if !ok || e.registers != 40 || e.unit != "cudaattn/decode" || len(e.source) != 64 {
		t.Errorf("CausalFlashAttentionDecode on sm_121 = %+v, %v; want 40 registers from cudaattn/decode", e, ok)
	}
}
