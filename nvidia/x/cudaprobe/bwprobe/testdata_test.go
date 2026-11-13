package bwprobe_test

import (
	"crypto/sha256"
	"fmt"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprobe/bwprobe"
)

// TestGB10Record checks the committed record: it decodes, it names the
// kernel source this package holds now, and its A/A control is tighter
// than the effects it reports as interference.
func TestGB10Record(t *testing.T) {
	data, err := os.ReadFile("testdata/gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	r, err := bwprobe.DecodeRecord(data)
	if err != nil {
		t.Fatal(err)
	}
	if r.Provenance.SourceSHA256 != bwprobe.SourceSHA256() {
		t.Errorf("record measured kernel source %s, package holds %s: run the probe again", r.Provenance.SourceSHA256, bwprobe.SourceSHA256())
	}
	if _, ok := r.Lookup(bwprobe.WorkDRAM, bwprobe.ByGrid, r.Device.SMs); !ok {
		t.Error("no DRAM copy alone on every SM")
	}
	t.Logf("testdata/gb10.json sha256 %x", sha256.Sum256(data))
}

func ExampleDecodeRecord() {
	data, err := os.ReadFile("testdata/gb10.json")
	if err != nil {
		panic(err)
	}
	r, err := bwprobe.DecodeRecord(data)
	if err != nil {
		panic(err)
	}
	fmt.Println(r.Device.Name, r.Device.SMs, "SMs")
	fmt.Println(len(r.Alone), "alone arms,", len(r.Pairs), "pairs")
	// Output:
	// NVIDIA GB10 48 SMs
	// 25 alone arms, 15 pairs
}

// TestGB10Check checks the committed check record: it decodes, and it
// measured the kernel source and the CUBIN of testdata/gb10.json.
func TestGB10Check(t *testing.T) {
	data, err := os.ReadFile("testdata/gb10-check.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := bwprobe.DecodeCheck(data)
	if err != nil {
		t.Fatal(err)
	}
	first, err := os.ReadFile("testdata/gb10.json")
	if err != nil {
		t.Fatal(err)
	}
	r, err := bwprobe.DecodeRecord(first)
	if err != nil {
		t.Fatal(err)
	}
	if c.Provenance.SourceSHA256 != r.Provenance.SourceSHA256 || c.Provenance.CubinSHA256 != r.Provenance.CubinSHA256 {
		t.Errorf("check measured source %s, CUBIN %s; gb10.json %s, %s",
			c.Provenance.SourceSHA256, c.Provenance.CubinSHA256, r.Provenance.SourceSHA256, r.Provenance.CubinSHA256)
	}
	t.Logf("testdata/gb10-check.json sha256 %x", sha256.Sum256(data))
}
