// Copyright 2026 The Authors. All rights reserved.

package data

import (
	"encoding/binary"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"
)

var (
	npyMagic     = "\x93NUMPY"
	npyShapeRE   = regexp.MustCompile(`'shape'\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,?\s*\)`)
	npyDescrRE   = regexp.MustCompile(`'descr'\s*:\s*'([^']+)'`)
	npyFortranRE = regexp.MustCompile(`'fortran_order'\s*:\s*(True|False)`)
)

// LoadOffsets reads a NumPy .npy file containing a C-contiguous int64 (<i8)
// array of shape [N, 2] (such as SWE-PreTrain's offsets.npy).
func LoadOffsets(path string) ([][2]int64, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("data: read %s: %w", path, err)
	}
	return ParseOffsetsNPY(raw)
}

// ParseOffsetsNPY parses a NumPy .npy buffer containing a C-contiguous <i8
// array of shape [N, 2].
func ParseOffsetsNPY(raw []byte) ([][2]int64, error) {
	if len(raw) < 10 || string(raw[:6]) != npyMagic {
		return nil, fmt.Errorf("data: invalid npy magic")
	}
	major, minor := raw[6], raw[7]
	var hdrLen int
	var hdrStart int
	switch major {
	case 1:
		hdrLen = int(binary.LittleEndian.Uint16(raw[8:10]))
		hdrStart = 10
	case 2, 3:
		if len(raw) < 12 {
			return nil, fmt.Errorf("data: truncated npy v%d.%d header", major, minor)
		}
		hdrLen = int(binary.LittleEndian.Uint32(raw[8:12]))
		hdrStart = 12
	default:
		return nil, fmt.Errorf("data: unsupported npy version %d.%d", major, minor)
	}
	dataStart := hdrStart + hdrLen
	if dataStart > len(raw) {
		return nil, fmt.Errorf("data: npy header exceeds file size")
	}
	hdr := strings.TrimSpace(string(raw[hdrStart:dataStart]))

	dm := npyDescrRE.FindStringSubmatch(hdr)
	if dm == nil || dm[1] != "<i8" {
		got := ""
		if dm != nil {
			got = dm[1]
		}
		return nil, fmt.Errorf("data: expected npy descr '<i8', got %q", got)
	}
	fm := npyFortranRE.FindStringSubmatch(hdr)
	if fm == nil || fm[1] != "False" {
		return nil, fmt.Errorf("data: expected C-contiguous npy array")
	}
	sm := npyShapeRE.FindStringSubmatch(hdr)
	if sm == nil {
		return nil, fmt.Errorf("data: could not parse 2D shape from npy header %q", hdr)
	}
	rows, err := strconv.Atoi(sm[1])
	if err != nil || rows < 0 {
		return nil, fmt.Errorf("data: invalid row count in npy header")
	}
	cols, err := strconv.Atoi(sm[2])
	if err != nil || cols != 2 {
		return nil, fmt.Errorf("data: expected shape [N, 2], got [%d, %d]", rows, cols)
	}

	payload := raw[dataStart:]
	wantBytes := rows * 2 * 8
	if len(payload) != wantBytes {
		return nil, fmt.Errorf("data: npy payload len %d, want %d for [%d, 2] int64", len(payload), wantBytes, rows)
	}
	out := make([][2]int64, rows)
	for i := 0; i < rows; i++ {
		base := i * 16
		out[i][0] = int64(binary.LittleEndian.Uint64(payload[base : base+8]))
		out[i][1] = int64(binary.LittleEndian.Uint64(payload[base+8 : base+16]))
	}
	return out, nil
}
