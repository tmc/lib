package main

import (
	"bufio"
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// mixedArchCapture returns a capture holding the module images listed in
// testdata/kernels/mixed-image-archs.txt, each reduced to its ELF header,
// less the modules skip names.
func mixedArchCapture(t *testing.T, skip ...uint32) *cudaprof.Capture {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "kernels", "mixed-image-archs.txt"))
	if err != nil {
		t.Fatal(err)
	}
	cap := &cudaprof.Capture{Files: make(map[string][]byte)}
	sc := bufio.NewScanner(bytes.NewReader(data))
next:
	for sc.Scan() {
		line := sc.Text()
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var id, sm uint32
		if _, err := fmt.Sscan(line, &id, &sm); err != nil {
			t.Fatalf("%q: %v", line, err)
		}
		for _, s := range skip {
			if s == id {
				continue next
			}
		}
		file := fmt.Sprintf("module-id%d.cubin", id)
		cap.Files[file] = cubinHeader(sm)
		cap.Modules = append(cap.Modules, cudaprof.Module{ID: file, DriverID: id, Code: cudaprof.CodeFiles{CUBIN: file}})
	}
	if len(cap.Modules) == 0 {
		t.Fatal("fixture lists no modules")
	}
	return cap
}

// TestBlocksUnknownNamesImageArchs checks that a kernel's blocks per SM,
// when no architecture stands in for the device, say why: a capture whose
// module images were built for several architectures names them.
func TestBlocksUnknownNamesImageArchs(t *testing.T) {
	// The launch record of the kernel in the fixture's capture.
	launch := cudaprof.Resources{RegistersPerThread: known(108), StaticSharedBytes: known(0), DynamicSharedBytes: known(78916), ThreadsPerBlock: known(256)}
	id := &kernelIdentity{names: map[string]bool{"_p_matmul_ogs_NNN_bf16xbf16xbf16_16x256x64x1": true}, modules: map[uint32]bool{24: true}}
	tests := []struct {
		name      string
		cap       *cudaprof.Capture
		flag      string
		arch      string
		want      []string // in the reason blocks per SM are unknown
		wantNote  string   // in the report's coverage note
		wantKnown bool     // an architecture is named, so the reason is not about one
	}{
		{name: "captured images", cap: mixedArchCapture(t),
			want:     []string{"sm_120 and sm_121", "does not record its device", "-arch"},
			wantNote: "blk/SM is unknown: the capture does not record its device and its module images were built for sm_120 and sm_121"},
		{name: "without the sm_120 library", cap: mixedArchCapture(t, 27), arch: "sm_121", wantKnown: true,
			wantNote: "blk/SM is computed for sm_121, the architecture the module images were built for"},
		{name: "device named", cap: mixedArchCapture(t), flag: "sm_121", arch: "sm_121", wantKnown: true},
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
			note := archNote(tt.cap, arch, basis)
			if tt.wantNote == "" && note != "" || !strings.Contains(note, tt.wantNote) {
				t.Errorf("note = %q, want %q in it", note, tt.wantNote)
			}
		})
	}
}
