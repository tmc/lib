package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestRunCuVet(t *testing.T) {
	tmp := t.TempDir()
	badCU := filepath.Join(tmp, "bad.cu")
	goodCU := filepath.Join(tmp, "good.cu")
	os.WriteFile(badCU, []byte(`static __device__ void dq8_cp_async_4B(uint32_t s, const void* g) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(g));
}
`), 0o644)
	os.WriteFile(goodCU, []byte(`__global__ void add(const float* a, float* b) { b[threadIdx.x] += a[threadIdx.x]; }
`), 0o644)

	var out, errBuf bytes.Buffer
	if code := runCuVet([]string{"-json", badCU}, &out, &errBuf); code != 1 {
		t.Fatalf("bad.cu exit = %d, want 1 (stderr=%s)", code, errBuf.String())
	}
	var rep CuVetReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("decode json: %v", err)
	}
	if rep.OK || rep.VerificationLevel != "static-source-only" || len(rep.Findings) == 0 || rep.Findings[0].Check != "ptxclobber" {
		t.Fatalf("unexpected bad.cu report: %+v", rep)
	}

	out.Reset()
	errBuf.Reset()
	if code := runCuVet([]string{"-json", goodCU}, &out, &errBuf); code != 0 {
		t.Fatalf("good.cu exit = %d, want 0 (out=%s stderr=%s)", code, out.String(), errBuf.String())
	}
}

func TestCubinVetAllowDataOnly(t *testing.T) {
	// Minimal 64-bit CUDA ELF (EM_CUDA=190, EF_CUDA_SM121=121) with zero kernels.
	var hdr [64]byte
	copy(hdr[0:4], "\x7fELF")
	hdr[4] = 2                                     // ELFCLASS64
	hdr[5] = 1                                     // ELFDATA2LSB
	hdr[6] = 1                                     // EV_CURRENT
	binary.LittleEndian.PutUint16(hdr[16:18], 2)   // ET_EXEC
	binary.LittleEndian.PutUint16(hdr[18:20], 190) // EM_CUDA
	binary.LittleEndian.PutUint32(hdr[20:24], 1)   // EV_CURRENT
	binary.LittleEndian.PutUint32(hdr[48:52], 121) // e_flags SM 121
	binary.LittleEndian.PutUint16(hdr[52:54], 64)  // e_ehsize

	p := filepath.Join(t.TempDir(), "data_only.cubin")
	if err := os.WriteFile(p, hdr[:], 0o644); err != nil {
		t.Fatal(err)
	}

	var out, errBuf bytes.Buffer
	if code := runCubinVet([]string{p}, &out, &errBuf); code == 0 {
		t.Fatalf("data-only cubin without --allow-data-only unexpectedly exited 0")
	}

	out.Reset()
	errBuf.Reset()
	if code := runCubinVet([]string{"--allow-data-only", "-json", p}, &out, &errBuf); code != 0 {
		t.Fatalf("data-only cubin with --allow-data-only exit = %d, want 0 (stderr=%s)", code, errBuf.String())
	}
	var rep CubinVetReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("decode json: %v", err)
	}
	if !rep.OK || len(rep.Kernels) != 0 {
		t.Fatalf("unexpected data-only report: %+v", rep)
	}
}
