package obsprofcore_test

import (
	"bytes"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"strings"
	"testing"
	// oversizeFixture returns a capture holding want files, which is more than the
	// default MaxCaptureFiles bound admits.
)

func oversizeFixture(want int) *obsprofcore.Capture {
	c := validFixture()
	for i := len(c.Files); i < want; i++ {
		c.Files[fmt.Sprintf("pad-%04d.txt", i)] = []byte("pad\n")
	}
	return c
}

// TestLimitsDefaults pins that the zero value and every unset field mean the
// exported package constants, so a caller can raise one bound alone.
func TestLimitsDefaults(t *testing.T) {
	c := oversizeFixture(obsprofcore.MaxCaptureFiles + 1)
	var buf bytes.Buffer
	// A zero Limits must behave exactly like the package default.
	wantErr := obsprofcore.Write(&buf, c)
	if wantErr == nil {
		t.Fatal("default Write admitted more than MaxCaptureFiles")
	}
	buf.Reset()
	if err := obsprofcore.WriteLimits(&buf, c, obsprofcore.Limits{}); err == nil || err.Error() != wantErr.Error() {
		t.Fatalf("zero Limits = %v, want %v", err, wantErr)
	}
	// Raising an unrelated field must not relax the file-count bound.
	buf.Reset()
	if err := obsprofcore.WriteLimits(&buf, c, obsprofcore.Limits{TotalBytes: 1 << 40}); err == nil || err.Error() != wantErr.Error() {
		t.Fatalf("unrelated raise = %v, want %v", err, wantErr)
	}
}

// TestWriteReadLimitsRaiseIsExplicit pins that a raised producer bound is not a
// raised consumer bound: the same bytes still need an explicit raise to be read
// back, so no default reader inherits a producer's budget.
func TestWriteReadLimitsRaiseIsExplicit(t *testing.T) {
	c := oversizeFixture(obsprofcore.MaxCaptureFiles + 1)
	raised := obsprofcore.Limits{Files: obsprofcore.MaxCaptureFiles + 64}

	var buf bytes.Buffer
	if err := obsprofcore.WriteLimits(&buf, c, raised); err != nil {
		t.Fatalf("raised Write: %v", err)
	}
	encoded := buf.Bytes()

	if _, err := obsprofcore.Read(bytes.NewReader(encoded)); err == nil {
		t.Fatal("default Read accepted a capture written under a raised bound")
	} else if !strings.Contains(err.Error(), "file count exceeds limit") {
		t.Fatalf("default Read error = %v", err)
	}

	got, err := obsprofcore.ReadLimits(bytes.NewReader(encoded), raised)
	if err != nil {
		t.Fatalf("raised Read: %v", err)
	}
	if len(got.Files) != len(c.Files) {
		t.Fatalf("round trip files = %d, want %d", len(got.Files), len(c.Files))
	}
}

// TestWriteReadDirLimitsRaiseIsExplicit is the directory form of the same
// contract.
func TestWriteReadDirLimitsRaiseIsExplicit(t *testing.T) {
	c := oversizeFixture(obsprofcore.MaxCaptureFiles + 1)
	raised := obsprofcore.Limits{Files: obsprofcore.MaxCaptureFiles + 64}
	dir := t.TempDir() + "/capture"

	if err := obsprofcore.WriteDir(dir, c); err == nil {
		t.Fatal("default WriteDir admitted more than MaxCaptureFiles")
	}
	if err := obsprofcore.WriteDirLimits(dir, c, raised); err != nil {
		t.Fatalf("raised WriteDir: %v", err)
	}
	if _, err := obsprofcore.ReadDir(dir); err == nil {
		t.Fatal("default ReadDir accepted a directory written under a raised bound")
	}
	got, err := obsprofcore.ReadDirLimits(dir, raised)
	if err != nil {
		t.Fatalf("raised ReadDir: %v", err)
	}
	if len(got.Files) != len(c.Files) {
		t.Fatalf("round trip files = %d, want %d", len(got.Files), len(c.Files))
	}
}

// TestLimitsLowerBelowDefault pins that Limits is a real bound in both
// directions, not only an escape hatch: a caller may also tighten it.
func TestLimitsLowerBelowDefault(t *testing.T) {
	c := validFixture()
	tight := obsprofcore.Limits{FileBytes: 4}

	var buf bytes.Buffer
	if err := obsprofcore.WriteLimits(&buf, c, tight); err == nil {
		t.Fatal("tightened Write accepted an oversized file")
	}
	if err := obsprofcore.Write(&buf, c); err != nil {
		t.Fatalf("default Write: %v", err)
	}
	encoded := buf.Bytes()
	if _, err := obsprofcore.ReadLimits(bytes.NewReader(encoded), tight); err == nil {
		t.Fatal("tightened Read accepted an oversized embedded file")
	}
	if _, err := obsprofcore.Read(bytes.NewReader(encoded)); err != nil {
		t.Fatalf("default Read: %v", err)
	}

	dir := t.TempDir() + "/capture"
	if err := obsprofcore.WriteDirLimits(dir, c, tight); err == nil {
		t.Fatal("tightened WriteDir accepted an oversized file")
	}
	if err := obsprofcore.WriteDir(dir, c); err != nil {
		t.Fatalf("default WriteDir: %v", err)
	}
	if _, err := obsprofcore.ReadDirLimits(dir, tight); err == nil {
		t.Fatal("tightened ReadDir accepted an oversized file")
	}
	if _, err := obsprofcore.ReadDir(dir); err != nil {
		t.Fatalf("default ReadDir: %v", err)
	}
}

// TestLimitsInputBytes pins that InputBytes bounds the serialized profile
// itself, independently of the per-file bound.
func TestLimitsInputBytes(t *testing.T) {
	c := validFixture()
	var buf bytes.Buffer
	if err := obsprofcore.Write(&buf, c); err != nil {
		t.Fatalf("Write: %v", err)
	}
	encoded := buf.Bytes()
	tight := obsprofcore.Limits{InputBytes: int64(len(encoded)) - 1}
	if _, err := obsprofcore.ReadLimits(bytes.NewReader(encoded), tight); err == nil {
		t.Fatal("tightened Read accepted an oversized profile")
	}
	exact := obsprofcore.Limits{InputBytes: int64(len(encoded))}
	if _, err := obsprofcore.ReadLimits(bytes.NewReader(encoded), exact); err != nil {
		t.Fatalf("exact InputBytes: %v", err)
	}
}

// TestLimitsRecorded pins that a writer records the bounds it raised and that
// only a reader asking for them with Recorded admits the capture under them,
// in both the embedded and the directory form.
func TestLimitsRecorded(t *testing.T) {
	c := validFixture()
	c.Files["big.bin"] = bytes.Repeat([]byte{'x'}, obsprofcore.MaxCaptureFileBytes+1)
	raised := obsprofcore.Limits{FileBytes: obsprofcore.MaxCaptureFileBytes + 64}
	var buf bytes.Buffer
	if err := obsprofcore.WriteLimits(&buf, c, raised); err != nil {
		t.Fatalf("raised Write: %v", err)
	}
	encoded := buf.Bytes()
	if _, err := obsprofcore.Read(bytes.NewReader(encoded)); err == nil {
		t.Fatal("default Read admitted a capture over the default file bound")
	}
	got, err := obsprofcore.ReadLimits(bytes.NewReader(encoded), obsprofcore.Limits{Recorded: true})
	if err != nil {
		t.Fatalf("Recorded Read: %v", err)
	}
	if want := (obsprofcore.Limits{FileBytes: raised.FileBytes}); got.Limits != want {
		t.Errorf("read Limits = %+v, want %+v", got.Limits, want)
	}
	// An explicit bound overrides the recorded one, even downward.
	if _, err := obsprofcore.ReadLimits(bytes.NewReader(encoded), obsprofcore.Limits{FileBytes: 1 << 20, Recorded: true}); err == nil {
		t.Fatal("explicit FileBytes did not override the recorded bound")
	}

	// A capture read under its recorded bounds writes back out under them.
	dir := t.TempDir() + "/capture"
	if err := obsprofcore.WriteDir(dir, got); err == nil {
		t.Fatal("default WriteDir admitted a file over the default bound")
	}
	if err := obsprofcore.WriteDirLimits(dir, got, obsprofcore.Limits{Recorded: true}); err != nil {
		t.Fatalf("Recorded WriteDir: %v", err)
	}
	if _, err := obsprofcore.ReadDir(dir); err == nil {
		t.Fatal("default ReadDir admitted a file over the default bound")
	}
	if _, err := obsprofcore.ReadDirLimits(dir, obsprofcore.Limits{Recorded: true}); err != nil {
		t.Fatalf("Recorded ReadDir: %v", err)
	}
}

// TestLimitError pins that an oversized capture is refused with every bound
// it exceeds, each set to the value that would admit it.
func TestLimitError(t *testing.T) {
	c := validFixture()
	c.Files["big.bin"] = bytes.Repeat([]byte{'x'}, 100)
	var buf bytes.Buffer
	if err := obsprofcore.Write(&buf, c); err != nil {
		t.Fatal(err)
	}
	var total int64
	for _, data := range c.Files {
		total += int64(len(data))
	}
	tight := obsprofcore.Limits{FileBytes: 50, TotalBytes: 60}
	_, err := obsprofcore.ReadLimits(bytes.NewReader(buf.Bytes()), tight)
	var e *obsprofcore.LimitError
	if !errors.As(err, &e) {
		t.Fatalf("err = %v, want a *LimitError", err)
	}
	if e.File != "big.bin" || e.Need.FileBytes != 100 || e.Need.TotalBytes != total {
		t.Fatalf("LimitError = %+v, want big.bin, 100 and %d", e, total)
	}
	if _, err := obsprofcore.ReadLimits(bytes.NewReader(buf.Bytes()), e.Need); err != nil {
		t.Fatalf("read under the needed limits: %v", err)
	}
}
