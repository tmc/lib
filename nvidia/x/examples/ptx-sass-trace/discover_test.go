package main

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"os"
	"slices"
	"strings"
	"testing"
)

// TestDiscoverKernelsLegacyHeader checks that a cubin whose legacy header
// carries the toolkit version in e_version, as CUDA 12.9 nvcc writes,
// yields the same kernels as the image nvcc 13 wrote.
func TestDiscoverKernelsLegacyHeader(t *testing.T) {
	raw, err := os.ReadFile("testdata/kernels.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		t.Fatal(err)
	}
	want, err := discoverKernels(cubin)
	if err != nil || len(want) == 0 {
		t.Fatalf("discoverKernels = %v, %v", want, err)
	}
	legacy := bytes.Clone(cubin)
	legacy[elf.EI_OSABI], legacy[elf.EI_ABIVERSION] = 0x33, 7
	binary.LittleEndian.PutUint32(legacy[20:], 129)
	got, err := discoverKernels(legacy)
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("legacy header: discoverKernels = %v, %v; want %v", got, err, want)
	}
}
