package kernelsrccmd

import (
	"archive/tar"
	"bytes"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// archiveChild returns a command that writes data to its standard output
// and then exits, standing in for git archive.
func archiveChild(t *testing.T, data []byte) *exec.Cmd {
	t.Helper()
	path := filepath.Join(t.TempDir(), "stream")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("cat", path)
	t.Cleanup(func() {
		if cmd.Process != nil {
			cmd.Process.Kill()
		}
	})
	return cmd
}

// tarStream returns a tar archive holding one file named name with size
// bytes of content, followed by trailing bytes after the end-of-archive marker.
func tarStream(t *testing.T, name string, size, trailing int) []byte {
	t.Helper()
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	if err := tw.WriteHeader(&tar.Header{Name: name, Mode: 0o644, Size: int64(size), Typeflag: tar.TypeReg}); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write(make([]byte, size)); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	buf.Write(bytes.Repeat([]byte{'x'}, trailing))
	return buf.Bytes()
}

// runWithTimeout runs runArchive and fails the test if it does not return,
// which is what happens when the child blocks writing to an unread pipe.
func runWithTimeout(t *testing.T, cmd *exec.Cmd, read func(io.Reader) error) (readErr, waitErr error) {
	t.Helper()
	type result struct{ r, w error }
	done := make(chan result, 1)
	go func() {
		r, w := runArchive(cmd, read)
		done <- result{r, w}
	}()
	select {
	case res := <-done:
		return res.r, res.w
	case <-time.After(30 * time.Second):
		t.Fatal("runArchive did not return: child blocked writing to the pipe")
		return nil, nil
	}
}

// TestRunArchiveDrainsTrailingData checks that a child writing more than a
// pipe buffer after the end-of-archive marker does not block Wait.
func TestRunArchiveDrainsTrailingData(t *testing.T) {
	dst := t.TempDir()
	cmd := archiveChild(t, tarStream(t, "a.txt", 10, 1<<20))
	rerr, werr := runWithTimeout(t, cmd, func(r io.Reader) error { return untar(r, dst) })
	if rerr != nil || werr != nil {
		t.Fatalf("runArchive = %v, %v; want nil, nil", rerr, werr)
	}
	if _, err := os.Stat(filepath.Join(dst, "a.txt")); err != nil {
		t.Errorf("extracted file: %v", err)
	}
}

// TestRunArchiveExtractionError checks that an extraction error with a large
// unread remainder closes the pipe and returns the extraction error.
func TestRunArchiveExtractionError(t *testing.T) {
	dst := t.TempDir()
	cmd := archiveChild(t, tarStream(t, "../escape", 1<<20, 1<<20))
	rerr, _ := runWithTimeout(t, cmd, func(r io.Reader) error { return untar(r, dst) })
	if rerr == nil || !strings.Contains(rerr.Error(), "../escape") {
		t.Fatalf("read error = %v, want an error naming the entry", rerr)
	}
}
