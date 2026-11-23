package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// mixedArchCapture returns a capture holding the module images listed in
// testdata/kernels/mixed-image-archs.txt, each reduced to its ELF header.
// With edges set, its status carries a GPU reading at each capture-range
// edge that names the device the file names.
func mixedArchCapture(t *testing.T, edges bool) *cudaprof.Capture {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "kernels", "mixed-image-archs.txt"))
	if err != nil {
		t.Fatal(err)
	}
	cap := &cudaprof.Capture{Files: make(map[string][]byte)}
	device := ""
	sc := bufio.NewScanner(bytes.NewReader(data))
	for sc.Scan() {
		line := sc.Text()
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if name, ok := strings.CutPrefix(line, "device "); ok {
			device = name
			continue
		}
		var id, sm uint32
		if _, err := fmt.Sscan(line, &id, &sm); err != nil {
			t.Fatalf("%q: %v", line, err)
		}
		file := fmt.Sprintf("module-id%d.cubin", id)
		cap.Files[file] = cubinHeader(sm)
		cap.Modules = append(cap.Modules, cudaprof.Module{ID: file, DriverID: id, Code: cudaprof.CodeFiles{CUBIN: file}})
	}
	if len(cap.Modules) == 0 || device == "" {
		t.Fatal("fixture lists no modules or no device")
	}
	if edges {
		cap.Files["capture-status.json"] = edgeStatus(device, device)
	}
	return cap
}

// edgeStatus returns a capture status whose start and stop edges each carry
// a GPU reading of the named devices.
func edgeStatus(devices ...string) []byte {
	var readings []string
	for i, name := range devices {
		readings = append(readings, fmt.Sprintf(`{"index":%d,"name":%q,"sm_clock_mhz":2411}`, i, name))
	}
	gpu := `{"devices":[` + strings.Join(readings, ",") + `]}`
	return []byte(`{"status":{"phase_receipt":{"edges":[{"edge":"start","gpu":` + gpu + `},{"edge":"stop","gpu":` + gpu + `}]}}}`)
}

// TestEdgeDeviceArch checks that the device a capture names at its
// capture-range edges gives the architecture blocks per SM are computed
// for, ahead of what its module images were built for.
func TestEdgeDeviceArch(t *testing.T) {
	const basis = "device names at range edges"
	images := func(status []byte) *cudaprof.Capture {
		cap := mixedArchCapture(t, false)
		if status != nil {
			cap.Files["capture-status.json"] = status
		}
		return cap
	}
	tests := []struct {
		name        string
		cap         *cudaprof.Capture
		flag        string
		arch, basis string
		wantErr     string
	}{
		{name: "captured", cap: mixedArchCapture(t, true), arch: "sm_121", basis: basis},
		{name: "no edges", cap: mixedArchCapture(t, false)},
		{name: "edges without readings", cap: images([]byte(`{"status":{"phase_receipt":{"edges":[{"edge":"start"},{"edge":"stop","gpu":{"unavailable":"nvml init: library not found"}}]}}}`))},
		{name: "unwrapped status", cap: images([]byte(`{"phase_receipt":{"edges":[{"edge":"start","gpu":{"devices":[{"index":0,"name":"NVIDIA GB10"}]}}]}}`)), arch: "sm_121", basis: basis},
		{name: "name of no one product", cap: images(edgeStatus("NVIDIA H100"))},
		{name: "unlisted name", cap: images(edgeStatus("Some Other GPU"))},
		{name: "unnamed device", cap: images(edgeStatus("NVIDIA GB10", ""))},
		{name: "two architectures", cap: images(edgeStatus("NVIDIA GB10", "NVIDIA L4"))},
		{name: "two devices of one", cap: images(edgeStatus("NVIDIA L4", "NVIDIA L4")), arch: "sm_89", basis: basis},
		{name: "device over agreeing images", cap: &cudaprof.Capture{
			Files:   map[string][]byte{"a.cubin": cubinHeader(120), "capture-status.json": edgeStatus("NVIDIA GB10")},
			Modules: []cudaprof.Module{{ID: "a.cubin", Code: cudaprof.CodeFiles{CUBIN: "a.cubin"}}},
		}, arch: "sm_121", basis: basis},
		{name: "provenance over device", cap: func() *cudaprof.Capture {
			cap := images(edgeStatus("NVIDIA L4"))
			cap.Files["capture-provenance.json"] = []byte(`{"compute_capability":"12.1"}`)
			return cap
		}(), arch: "sm_121", basis: "capture provenance"},
		{name: "flag agrees", cap: mixedArchCapture(t, true), flag: "gb10", arch: "sm_121", basis: "-arch"},
		{name: "flag contradicts device", cap: mixedArchCapture(t, true), flag: "sm_120", wantErr: "device names at range edges say sm_121"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			arch, basis, err := resolveArch(tt.cap, tt.flag)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil || arch != tt.arch || basis != tt.basis {
				t.Errorf("resolveArch = %q, %q, %v; want %q, %q", arch, basis, err, tt.arch, tt.basis)
			}
		})
	}
}

// TestBlocksUnknownNamesImageArchs checks that a kernel's blocks per SM,
// when no architecture stands in for the device, say why: a capture whose
// module images were built for several architectures names them.
func TestBlocksUnknownNamesImageArchs(t *testing.T) {
	// The launch record of the kernel in the fixture's capture.
	launch := cudaprof.Resources{RegistersPerThread: known(108), StaticSharedBytes: known(0), DynamicSharedBytes: known(78916), ThreadsPerBlock: known(256)}
	id := &kernelIdentity{names: map[string]bool{"_p_matmul_ogs_NNN_bf16xbf16xbf16_16x256x64x1": true}, modules: map[uint32]bool{24: true}}
	images := func(devices ...string) *cudaprof.Capture {
		cap := mixedArchCapture(t, false)
		cap.Files["capture-status.json"] = edgeStatus(devices...)
		return cap
	}
	const unrecorded = "does not record its device's architecture"
	tests := []struct {
		name      string
		cap       *cudaprof.Capture
		flag      string
		arch      string
		want      []string // in the reason blocks per SM are unknown
		absent    string   // not in the reason
		wantNote  string   // in the report's coverage note
		wantKnown bool     // an architecture is named, so the reason is not about one
	}{
		{name: "captured images", cap: mixedArchCapture(t, false),
			want:     []string{"sm_120 and sm_121", "does not record its device's architecture", "-arch"},
			wantNote: "blk/SM is unknown: the capture does not record its device's architecture and its module images were built for sm_120 and sm_121"},
		{name: "device named at the edges", cap: mixedArchCapture(t, true), arch: "sm_121", wantKnown: true},
		// The capture does record its device; the table does not list it.
		{name: "unlisted device named at the edges", cap: images("Some Other GPU"),
			want:     []string{`range edges name "Some Other GPU", which the device table does not resolve to one architecture`, "sm_120 and sm_121", "-arch"},
			absent:   unrecorded,
			wantNote: `blk/SM is unknown: the capture's range edges name "Some Other GPU"`},
		{name: "devices of two architectures named at the edges", cap: images("NVIDIA GB10", "NVIDIA L4"),
			want:     []string{`range edges name "NVIDIA GB10", "NVIDIA L4", which`, "sm_120 and sm_121", "-arch"},
			absent:   unrecorded,
			wantNote: `range edges name "NVIDIA GB10", "NVIDIA L4", which`},
		{name: "unnamed device at the edges", cap: images(""),
			want:     []string{"range edges name an unnamed device, which", "-arch"},
			absent:   unrecorded,
			wantNote: "range edges name an unnamed device, which"},
		{name: "device named by flag", cap: mixedArchCapture(t, false), flag: "sm_121", arch: "sm_121", wantKnown: true},
		{name: "no images", cap: &cudaprof.Capture{},
			want: []string{"the capture records no device architecture", "-arch"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			arch, basis, err := resolveArch(tt.cap, tt.flag)
			if err != nil {
				t.Fatal(err)
			}
			if arch != tt.arch {
				t.Fatalf("arch = %q, want %q", arch, tt.arch)
			}
			got := newResourceResolver(tt.cap, arch, nil).resolve(launch, id)
			if got.BlocksPerSM != nil {
				t.Fatalf("blocks per SM = %d from an ELF header alone", *got.BlocksPerSM)
			}
			aboutArch := strings.Contains(got.BlocksPerSMUnknown, "-arch")
			if aboutArch == tt.wantKnown {
				t.Errorf("reason %q; architecture known = %v", got.BlocksPerSMUnknown, tt.wantKnown)
			}
			for _, want := range tt.want {
				if !strings.Contains(got.BlocksPerSMUnknown, want) {
					t.Errorf("reason %q lacks %q", got.BlocksPerSMUnknown, want)
				}
			}
			if tt.absent != "" && strings.Contains(got.BlocksPerSMUnknown, tt.absent) {
				t.Errorf("reason %q contains %q", got.BlocksPerSMUnknown, tt.absent)
			}
			note := archNote(tt.cap, arch, basis)
			if tt.wantNote == "" && note != "" || !strings.Contains(note, tt.wantNote) {
				t.Errorf("note = %q, want %q in it", note, tt.wantNote)
			}
		})
	}
}

// TestEdgeDeviceBlocksPerSM checks that blocks per SM are computed for the
// device a capture names at its capture-range edges when nothing else
// records one: the register comparison of two such captures reads the
// GB10's 65,536 registers per SM with no -arch.
func TestEdgeDeviceBlocksPerSM(t *testing.T) {
	capture := func(device string, ls ...registerLaunch) *cudaprof.Capture {
		cap := registerCapture(ls...)
		if device == "" {
			return cap
		}
		var wrapped struct {
			Status map[string]any `json:"status"`
		}
		if err := json.Unmarshal(cap.Files["capture-status.json"], &wrapped); err != nil {
			t.Fatal(err)
		}
		gpu := map[string]any{"devices": []any{map[string]any{"index": 0, "name": device, "sm_clock_mhz": 2411}}}
		receipt := wrapped.Status["phase_receipt"].(map[string]any)
		receipt["edges"] = []any{
			map[string]any{"edge": "start", "gpu": gpu},
			map[string]any{"edge": "stop", "gpu": gpu},
		}
		data, err := json.Marshal(wrapped)
		if err != nil {
			t.Fatal(err)
		}
		cap.Files["capture-status.json"] = data
		return cap
	}
	tests := []struct {
		name         string
		device       string
		arch         string
		perSM        int
		base, target int // blocks per SM, -1 when unknown
	}{
		// 32 -> 64 registers at 256 threads: 8,192 -> 16,384 a block.
		{name: "GB10 at the edges", device: "NVIDIA GB10", arch: "sm_121", perSM: 65536, base: 6, target: 4},
		{name: "no device named", base: -1, target: -1},
		{name: "unlisted device", device: "Some Other GPU", base: -1, target: -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			base := writeCaseCapture(t, dir, "base.pprof", capture(tt.device, registerLaunch{"k1", 32, 256}))
			target := writeCaseCapture(t, dir, "target.pprof", capture(tt.device, registerLaunch{"k1", 64, 256}))
			var out bytes.Buffer
			if err := runCompareCommand([]string{"-json", base, target}, &out); err != nil {
				t.Fatal(err)
			}
			var c Comparison
			if err := json.Unmarshal(out.Bytes(), &c); err != nil {
				t.Fatal(err)
			}
			reg := c.Registers
			if reg == nil || len(reg.Ops) != 1 {
				t.Fatalf("register comparison = %+v, want one row", reg)
			}
			if reg.Arch != tt.arch || reg.RegistersPerSM != tt.perSM {
				t.Errorf("arch %q, %d registers per SM; want %q, %d", reg.Arch, reg.RegistersPerSM, tt.arch, tt.perSM)
			}
			blocks := func(p *int) int {
				if p == nil {
					return -1
				}
				return *p
			}
			o := reg.Ops[0]
			if got, want := blocks(o.Base.BlocksPerSM), tt.base; got != want {
				t.Errorf("base blocks per SM = %d, want %d", got, want)
			}
			if got, want := blocks(o.Target.BlocksPerSM), tt.target; got != want {
				t.Errorf("target blocks per SM = %d, want %d", got, want)
			}
		})
	}
}
