package eval

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestCompareKernelBoundariesNeedsTypedSnapshotsForTolerance(t *testing.T) {
	bytesOf := func(v float32) []byte {
		return binary.LittleEndian.AppendUint32(nil, math.Float32bits(v))
	}
	for _, retain := range []bool{false, true} {
		a, err := ChecksumKernelBuffer(0, "f32", bytesOf(1), retain)
		if err != nil {
			t.Fatal(err)
		}
		b, err := ChecksumKernelBuffer(0, "f32", bytesOf(math.Nextafter32(1, 2)), retain)
		if err != nil {
			t.Fatal(err)
		}
		x := []KernelBoundaryRecord{{Kernel: "k", Outputs: []BufferChecksum{a}}}
		y := []KernelBoundaryRecord{{Kernel: "k", Outputs: []BufferChecksum{b}}}
		exact, err := CompareKernelBoundaries(x, y, 0, 0)
		if err != nil || exact == nil || !exact.InputsIdentical || !exact.OutputsDiffer {
			t.Fatalf("exact = %+v, %v", exact, err)
		}
		tolerant, err := CompareKernelBoundaries(x, y, 1e-6, 0)
		if err != nil || (tolerant == nil) != retain {
			t.Fatalf("retain=%t tolerant=%+v, %v", retain, tolerant, err)
		}
	}
}
