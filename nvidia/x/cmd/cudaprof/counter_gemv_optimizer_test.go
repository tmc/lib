package main

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestOptimizerGEMVOracle(t *testing.T) {
	t.Setenv("GPU_LOCK_HELD", "")
	var out bytes.Buffer
	if err := runCounterGEMV([]string{"optimizer", "-oracle", "-rows", "1", "-cols", "1"}, &out); err != nil {
		t.Fatal(err)
	}
	want := fmt.Sprintf("gemv-ok rows=1 cols=1 iterations=4 output_sha256=%s\n", counterGEMVFloatHash([]float32{-3}))
	if out.String() != want {
		t.Fatalf("witness = %q, want %q", out.String(), want)
	}
	path := filepath.Join(t.TempDir(), "digest")
	if err := writeOptimizerGEMVDigest(path, out.String()); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil || string(b) != fmt.Sprintf("%x\n", sha256.Sum256(out.Bytes())) {
		t.Fatalf("digest = %q: %v", b, err)
	}
}

func TestOptimizerGEMVCubin(t *testing.T) {
	header := make([]byte, 64)
	copy(header, "\x7fELF\x02\x01\x01")
	binary.LittleEndian.PutUint16(header[16:], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(header[18:], uint16(elf.EM_CUDA))
	binary.LittleEndian.PutUint32(header[20:], 1)
	binary.LittleEndian.PutUint16(header[52:], 64)
	path := filepath.Join(t.TempDir(), "kernel.cubin")
	if err := os.WriteFile(path, header, 0600); err != nil {
		t.Fatal(err)
	}
	digest := fmt.Sprintf("%x", sha256.Sum256(header))
	other := fmt.Sprintf("%x", sha256.Sum256([]byte("other candidate")))
	got, err := readOptimizerGEMVCubin(path, other+","+digest)
	if err != nil || !bytes.Equal(got, header) {
		t.Fatalf("read = %x: %v", got, err)
	}
	if _, err := readOptimizerGEMVCubin(path, other+","+other); err == nil || !strings.Contains(err.Error(), "audited digest") {
		t.Fatalf("mismatched input accepted: %v", err)
	}
	binary.LittleEndian.PutUint16(header[18:], uint16(elf.EM_AARCH64))
	if err := os.WriteFile(path, header, 0600); err != nil {
		t.Fatal(err)
	}
	digest = fmt.Sprintf("%x", sha256.Sum256(header))
	if _, err := readOptimizerGEMVCubin(path, other+","+digest); err == nil || !strings.Contains(err.Error(), "CUDA executable") {
		t.Fatalf("non-CUDA ELF accepted: %v", err)
	}
}

func TestOptimizerGEMVCompletionOrder(t *testing.T) {
	for _, syncErr := range []error{nil, errors.New("sync failed")} {
		var events []string
		err := emitOptimizerGEMVCompletion("bound marker", func() error {
			events = append(events, "sync")
			return syncErr
		}, func(marker string) {
			events = append(events, marker)
		})
		want := []string{"sync"}
		if syncErr == nil {
			want = append(want, "bound marker")
		}
		if !errors.Is(err, syncErr) || !slices.Equal(events, want) {
			t.Fatalf("emitter produced %v and %v, want %v and %v", events, err, want, syncErr)
		}
	}
}

func TestOptimizerGEMVRejectsForgedLock(t *testing.T) {
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("GPU_LOCKDIR", filepath.Join(t.TempDir(), "absent-lock"))
	out := filepath.Join(t.TempDir(), "digest")
	args := []string{"optimizer", "-cubin", "missing.cubin", "-artifact-sha256s", "unused", "-output-digest-file", out}
	var stdout bytes.Buffer
	if err := runCounterGEMV(args, &stdout); err == nil || !strings.Contains(err.Error(), "artifact SHA256 digests") {
		t.Fatalf("after lock.Ensure returned %v, want artifact SHA256 digest validation error", err)
	}
	if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) || stdout.Len() != 0 {
		t.Fatalf("failed run produced output: %q, file error %v", &stdout, err)
	}
}
