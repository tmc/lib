package advise

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

type blockSizeCase struct {
	name                       string
	registers, shared, threads int
	want, absent               []string
	none                       bool // no occupancy finding at all
}

// readBlockSizeCases reads testdata/kernelhub-block-size.txt. Every kernel
// in it ran a block the device accepts, so none may be told to fit the limit.
func readBlockSizeCases(t *testing.T) []blockSizeCase {
	t.Helper()
	f, err := os.Open("testdata/kernelhub-block-size.txt")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var cases []blockSizeCase
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		c := blockSizeCase{
			want:   []string{"constrained by block_size", "is within the 1024-thread limit", "32 of an SM's 48 warps"},
			absent: []string{"fit within", "cannot launch"},
		}
		if _, err := fmt.Sscan(line, &c.name, &c.registers, &c.shared, &c.threads); err != nil {
			t.Fatalf("%q: %v", line, err)
		}
		cases = append(cases, c)
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if len(cases) == 0 {
		t.Fatal("fixture holds no kernels")
	}
	return cases
}

func TestOccupancyBlockSizeAdvice(t *testing.T) {
	tests := append(readBlockSizeCases(t),
		blockSizeCase{
			name: "over the limit", registers: 31, threads: 1025,
			want:   []string{"(<= 1024 threads per block)", "1025 threads per block cannot launch"},
			absent: []string{"is within"},
		},
		blockSizeCase{
			name: "warps left over", registers: 31, threads: 640,
			want:   []string{"640 threads/block is within the 1024-thread limit", "40 of an SM's 48 warps", "512 threads (16 warps) models 3 blocks/SM"},
			absent: []string{"fit within", "cannot launch"},
		},
		// With more than 40 registers a block of 24 warps no longer fits
		// twice, and the largest smaller block that models more does not
		// divide the SM's 48 warps.
		blockSizeCase{
			name: "largest smaller block at 44 registers", registers: 44, threads: 1024,
			want:   []string{"32 of an SM's 48 warps", "A block of 672 threads (21 warps) models 2 blocks/SM (42 warps, 87.5% occupancy)"},
			absent: []string{"fit within", "cannot launch", "A block of 384 threads"},
		},
		blockSizeCase{
			name: "largest smaller block at 52 registers", registers: 52, threads: 1024,
			want:   []string{"32 of an SM's 48 warps", "A block of 576 threads (18 warps) models 2 blocks/SM (36 warps, 75.0% occupancy)"},
			absent: []string{"fit within", "cannot launch", "A block of 384 threads"},
		},
		blockSizeCase{
			name: "largest smaller block from 640 threads", registers: 44, threads: 640,
			want:   []string{"40 of an SM's 48 warps", "A block of 448 threads (14 warps) models 3 blocks/SM (42 warps, 87.5% occupancy)"},
			absent: []string{"fit within", "cannot launch", "A block of 192 threads"},
		},
		blockSizeCase{
			name: "no smaller block helps", registers: 63, threads: 1024,
			want:   []string{"is within the 1024-thread limit", "No smaller block"},
			absent: []string{"fit within", "cannot launch"},
		},
		blockSizeCase{name: "fills the SM", registers: 31, threads: 512, none: true},
	)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			k := kernelResource{KernelResourceInfo: sass.KernelResourceInfo{Name: tt.name, Registers: tt.registers, SharedMemBytes: tt.shared}}
			launches := map[string]launchRecord{tt.name: {BlockThreads: tt.threads}}
			var report Report
			auditCUBINResourceOccupancy(&obsprofcore.Capture{Metadata: []byte(`{"architecture":"sm_121"}`)}, &report, []kernelResource{k}, launches, nil, nil)
			var item *Item
			for i := range report.Items {
				if report.Items[i].Rule == "occupancy" {
					item = &report.Items[i]
				}
			}
			if tt.none {
				if item != nil {
					t.Fatalf("occupancy finding for a full SM: %s", item.Finding)
				}
				return
			}
			if item == nil {
				t.Fatal("no occupancy finding")
			}
			text := item.Finding + " " + item.ActionableRecommendation
			for _, want := range tt.want {
				if !strings.Contains(text, want) {
					t.Errorf("missing %q in %s", want, text)
				}
			}
			for _, absent := range tt.absent {
				if strings.Contains(text, absent) {
					t.Errorf("unwanted %q in %s", absent, text)
				}
			}
		})
	}
}
