package safetensors

import (
	"bytes"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/filemap"
)

// A Mapped is a safetensors file held as one byte slice, usually a read-only
// memory mapping of the file. [Mapped.TensorBytes] returns subslices of it,
// so reading a tensor copies nothing.
type Mapped struct {
	*File

	data []byte
	fm   *filemap.File
}

// Map maps the named file read-only with [filemap.Open] and validates its
// header as [NewFile] does.
func Map(name string) (*Mapped, error) {
	fm, err := filemap.Open(name)
	if err != nil {
		return nil, fmt.Errorf("safetensors: %w", err)
	}
	m, err := View(fm.Bytes())
	if err != nil {
		fm.Close()
		return nil, fmt.Errorf("%w (%s)", err, name)
	}
	m.fm = fm
	return m, nil
}

// View validates data, a complete safetensors file, as [NewFile] does and
// returns a view of it that does not copy it. data must not be modified
// while the view is in use.
func View(data []byte) (*Mapped, error) {
	f, err := NewFile(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, err
	}
	return &Mapped{File: f, data: data}, nil
}

// Bytes returns the whole file. It is nil after Close.
func (m *Mapped) Bytes() []byte { return m.data }

// TensorBytes returns the named tensor's bytes as a subslice of the file,
// with its capacity clipped to its length. The slice must not be written,
// and it is invalid after Close.
func (m *Mapped) TensorBytes(name string) ([]byte, error) {
	if m.data == nil {
		return nil, errors.New("safetensors: mapped file is closed")
	}
	info, ok := m.Info(name)
	if !ok {
		return nil, fmt.Errorf("safetensors: no tensor %q", name)
	}
	start := m.base + info.Offset
	end := start + info.Size
	return m.data[start:end:end], nil
}

// Close releases the mapping if the Mapped came from [Map]. It is safe to
// call more than once.
func (m *Mapped) Close() error {
	m.data = nil
	if m.fm == nil {
		return nil
	}
	fm := m.fm
	m.fm = nil
	return fm.Close()
}
