package filemap

import (
	"errors"
	"fmt"
	"io"
	"os"
	"sync"
)

// A File is a read-only view of a whole file's contents. The zero value is
// not usable; construct one with [Open].
type File struct {
	mu     sync.Mutex
	data   []byte
	mapped bool
}

// Open maps the named file read-only. An empty file or a directory is an
// error: neither can be mapped.
func Open(name string) (*File, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, fmt.Errorf("filemap: %w", err)
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("filemap: %w", err)
	}
	switch {
	case st.IsDir():
		return nil, fmt.Errorf("filemap: %s is a directory", name)
	case st.Size() == 0:
		return nil, fmt.Errorf("filemap: %s is empty", name)
	case int64(int(st.Size())) != st.Size():
		return nil, fmt.Errorf("filemap: %s is too large to map (%d bytes)", name, st.Size())
	}
	data, mapped, err := mapFile(f, int(st.Size()))
	if err != nil {
		return nil, fmt.Errorf("filemap: map %s: %w", name, err)
	}
	return &File{data: data, mapped: mapped}, nil
}

// Bytes returns the file's contents. The slice must not be written, and it
// is invalid after Close. Bytes returns nil after Close.
func (f *File) Bytes() []byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.data
}

// Len returns the file's size in bytes, or 0 after Close.
func (f *File) Len() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.data)
}

// Mapped reports whether the contents are a memory mapping of the file
// rather than a copy of it in the Go heap.
func (f *File) Mapped() bool { return f.mapped }

// ReadAt implements [io.ReaderAt] over the file's contents.
func (f *File) ReadAt(p []byte, off int64) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.data == nil {
		return 0, errors.New("filemap: read after close")
	}
	if off < 0 {
		return 0, errors.New("filemap: negative offset")
	}
	if off >= int64(len(f.data)) {
		return 0, io.EOF
	}
	n := copy(p, f.data[off:])
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

// Close releases the mapping. It is safe to call more than once.
func (f *File) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	data := f.data
	f.data = nil
	if data == nil || !f.mapped {
		return nil
	}
	if err := unmap(data); err != nil {
		return fmt.Errorf("filemap: munmap: %w", err)
	}
	return nil
}
