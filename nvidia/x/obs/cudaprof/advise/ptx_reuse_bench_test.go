package advise

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"strings"
	"testing"
)

func BenchmarkAnalyzePTX(b *testing.B) {
	var source strings.Builder
	source.WriteString(".version 8.0\n.target sm_90a\n.address_size 64\n")
	for i := 0; i < 128; i++ {
		fmt.Fprintf(&source, ".visible .entry work%d() .maxntid 128, 1, 1 { ret; }\n", i)
	}
	cap := &obsprofcore.Capture{Files: map[string][]byte{"kernels.ptx": []byte(source.String())}}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Analyze(cap); err != nil {
			b.Fatal(err)
		}
	}
}
