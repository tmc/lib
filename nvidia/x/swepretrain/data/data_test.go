// Copyright 2026 The Authors. All rights reserved.

package data

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadSplitAndLoader(t *testing.T) {
	dir := t.TempDir()
	// Build 4 synthetic sessions of length 8 each (32 tokens total).
	const nTok = 32
	buf := make([]byte, nTok*4)
	for s := 0; s < 4; s++ {
		base := s * 8
		binary.LittleEndian.PutUint32(buf[base*4:], uint32(BOSID))
		for j := 1; j < 7; j++ {
			binary.LittleEndian.PutUint32(buf[(base+j)*4:], uint32(100+base+j))
		}
		binary.LittleEndian.PutUint32(buf[(base+7)*4:], uint32(EOSID))
	}
	if err := os.WriteFile(filepath.Join(dir, "tokens.bin"), buf, 0o644); err != nil {
		t.Fatal(err)
	}
	// Write a valid v1.0 .npy header for [4, 2] <i8.
	hdr := "{'descr': '<i8', 'fortran_order': False, 'shape': (4, 2), }"
	pad := 64 - (10+len(hdr)+1)%64
	if pad == 64 {
		pad = 0
	}
	hdrFull := hdr + strings.Repeat(" ", pad) + "\n"
	npy := make([]byte, 10+len(hdrFull)+4*2*8)
	copy(npy[:6], "\x93NUMPY")
	npy[6], npy[7] = 1, 0
	binary.LittleEndian.PutUint16(npy[8:10], uint16(len(hdrFull)))
	copy(npy[10:], hdrFull)
	offBase := 10 + len(hdrFull)
	for s := 0; s < 4; s++ {
		binary.LittleEndian.PutUint64(npy[offBase+s*16:], uint64(s*8))
		binary.LittleEndian.PutUint64(npy[offBase+s*16+8:], uint64((s+1)*8))
	}
	if err := os.WriteFile(filepath.Join(dir, "offsets.npy"), npy, 0o644); err != nil {
		t.Fatal(err)
	}

	toks, offs, err := LoadSplit(dir)
	if err != nil {
		t.Fatalf("LoadSplit: %v", err)
	}
	defer toks.Close()
	if len(offs) != 4 || toks.Len() != nTok {
		t.Fatalf("got offs=%d toks=%d, want 4, %d", len(offs), toks.Len(), nTok)
	}

	loader, err := NewLoader(toks, 8, 2, 0, 1, 42, 0)
	if err != nil {
		t.Fatalf("NewLoader: %v", err)
	}
	batch0, err := loader.Next()
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	if len(batch0) != 16 {
		t.Fatalf("batch len = %d, want 16", len(batch0))
	}
	if batch0[0] != BOSID || batch0[7] != EOSID || batch0[8] != BOSID || batch0[15] != EOSID {
		t.Fatalf("unexpected window boundaries in batch: %v", batch0)
	}
}

func TestWindowPermParityWithNumPy(t *testing.T) {
	pyScript := `
import json, math
import numpy as np
cases = [
    (63096, 42),
    (63096, 43),
    (494, 42),
    (1000, 0),
    (1000, 1),
    (99991, 123456),
    (2, 7),
    (17, 99),
    (65536, 42),
    (1048576, 42),
]
out = []
for n, seed in cases:
    rng = np.random.default_rng(seed)
    while True:
        a = int(rng.integers(1, n))
        if math.gcd(a, n) == 1:
            break
    b = int(rng.integers(0, n))
    out.append({"n": n, "seed": seed, "a": a, "b": b})
print(json.dumps(out))
`
	cmd := exec.Command("python3", "-c", pyScript)
	raw, err := cmd.CombinedOutput()
	if err != nil {
		if strings.Contains(string(raw), "No module named 'numpy'") {
			t.Skipf("numpy not installed: %s", raw)
		}
		t.Fatalf("python numpy oracle failed: %v\n%s", err, raw)
	}
	var want []struct {
		N    int64  `json:"n"`
		Seed uint64 `json:"seed"`
		A    int64  `json:"a"`
		B    int64  `json:"b"`
	}
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	for _, tc := range want {
		got, err := NewWindowPermFromSeed(tc.N, tc.Seed)
		if err != nil {
			t.Fatalf("NewWindowPermFromSeed(%d, %d): %v", tc.N, tc.Seed, err)
		}
		if got.A != tc.A || got.B != tc.B {
			t.Errorf("n=%d seed=%d: got (a=%d, b=%d), want (a=%d, b=%d)",
				tc.N, tc.Seed, got.A, got.B, tc.A, tc.B)
		}
	}
}

func TestDevOffsetsAndSessionsFixture(t *testing.T) {
	offPath := "/Users/tmc/tmp/swe-pretrain/20261207-gb10/fixtures/offsets.npy"
	sessPath := "/Users/tmc/tmp/swe-pretrain/20261207-gb10/fixtures/sessions.jsonl.gz"
	if _, err := os.Stat(offPath); err != nil {
		t.Skipf("offsets.npy fixture not present: %v", err)
	}
	offs, err := LoadOffsets(offPath)
	if err != nil {
		t.Fatalf("LoadOffsets: %v", err)
	}
	if len(offs) != 495 {
		t.Fatalf("got %d offsets, want 495", len(offs))
	}
	if offs[0][0] != 0 || offs[len(offs)-1][1] != 16191950 {
		t.Fatalf("unexpected dev offset bounds: first=%v last=%v", offs[0], offs[len(offs)-1])
	}

	if _, err := os.Stat(sessPath); err == nil {
		s50, err := ReadSessions(sessPath, 50)
		if err != nil {
			t.Fatalf("ReadSessions(50): %v", err)
		}
		if len(s50) != 50 {
			t.Fatalf("got %d sessions, want 50", len(s50))
		}
	}
}
