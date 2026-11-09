package stepdesc

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
)

// Record kinds in a log.
const (
	kindPreamble   = 'P'
	kindDescriptor = 'D'
	kindResult     = 'R'
)

// maxPreamble bounds the encoded preamble.
const maxPreamble = 1 << 20

// A Preamble begins every log file. It names what a replay needs to match:
// the model and the settings the run started with.
type Preamble struct {
	// ModelHash identifies the model weights and configuration.
	ModelHash string `json:"model_hash"`
	// Settings is the settings snapshot taken at startup.
	Settings json.RawMessage `json:"settings,omitempty"`
	// StartUnixNano is when the run started.
	StartUnixNano int64 `json:"start_unix_nano"`
	// Segment counts the files of one rotated log, from 0.
	Segment int `json:"segment"`
}

// A Result is what one step produced: the next token of each output row,
// in order, or the failure of the whole step.
type Result struct {
	StepID uint64
	Tokens []int32
	Failed bool
}

// A LogWriter appends descriptors and results to a log.
type LogWriter struct {
	w   *bufio.Writer
	n   int64
	buf []byte
}

// NewLogWriter writes p to w and returns a LogWriter appending to w.
// Records are buffered until Flush.
func NewLogWriter(w io.Writer, p Preamble) (*LogWriter, error) {
	l := &LogWriter{w: bufio.NewWriterSize(w, 64<<10)}
	js, err := json.Marshal(p)
	if err != nil {
		return nil, fmt.Errorf("stepdesc: encode preamble: %w", err)
	}
	if len(js) > maxPreamble {
		return nil, fmt.Errorf("stepdesc: preamble of %d bytes, more than %d", len(js), maxPreamble)
	}
	b := append(l.buf[:0], kindPreamble)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(js)))
	b = append(b, js...)
	b = binary.LittleEndian.AppendUint32(b, crc32.Checksum(js, castagnoli))
	if err := l.write(b); err != nil {
		return nil, err
	}
	return l, nil
}

// Size returns the number of bytes written so far.
func (l *LogWriter) Size() int64 { return l.n }

// WriteDescriptor appends d.
func (l *LogWriter) WriteDescriptor(d *Descriptor) error {
	b, err := d.AppendBinary(append(l.buf[:0], kindDescriptor))
	if err != nil {
		return err
	}
	return l.write(b)
}

// WriteResult appends r.
func (l *LogWriter) WriteResult(r Result) error {
	if len(r.Tokens) > MaxOutputs {
		return fmt.Errorf("stepdesc: result of %d tokens, more than %d", len(r.Tokens), MaxOutputs)
	}
	le := binary.LittleEndian
	b := append(l.buf[:0], kindResult)
	start := len(b)
	b = le.AppendUint64(b, r.StepID)
	failed := uint32(0)
	if r.Failed {
		failed = 1
	}
	b = le.AppendUint32(b, failed)
	b = le.AppendUint32(b, uint32(len(r.Tokens)))
	for _, t := range r.Tokens {
		b = le.AppendUint32(b, uint32(t))
	}
	b = le.AppendUint32(b, crc32.Checksum(b[start:], castagnoli))
	return l.write(b)
}

func (l *LogWriter) write(b []byte) error {
	l.buf = b
	n, err := l.w.Write(b)
	l.n += int64(n)
	if err != nil {
		return fmt.Errorf("stepdesc: write log: %w", err)
	}
	return nil
}

// Flush writes buffered records to the underlying writer.
func (l *LogWriter) Flush() error {
	if err := l.w.Flush(); err != nil {
		return fmt.Errorf("stepdesc: flush log: %w", err)
	}
	return nil
}

// A Record is one entry of a log: exactly one field is set.
type Record struct {
	Preamble   *Preamble
	Descriptor *Descriptor
	Result     *Result
}

// A LogReader reads the records of a log.
type LogReader struct {
	r *bufio.Reader
}

// NewLogReader returns a LogReader reading from r.
func NewLogReader(r io.Reader) *LogReader {
	return &LogReader{r: bufio.NewReaderSize(r, 64<<10)}
}

// Next returns the next record, or io.EOF at the end of the log.
func (l *LogReader) Next() (Record, error) {
	kind, err := l.r.ReadByte()
	if err != nil {
		if err == io.EOF {
			return Record{}, io.EOF
		}
		return Record{}, fmt.Errorf("stepdesc: read log: %w", err)
	}
	switch kind {
	case kindPreamble:
		p, err := l.preamble()
		return Record{Preamble: p}, err
	case kindDescriptor:
		d, err := Decode(l.r)
		if err == io.EOF {
			err = fmt.Errorf("stepdesc: read log: %w", io.ErrUnexpectedEOF)
		}
		return Record{Descriptor: d}, err
	case kindResult:
		r, err := l.result()
		return Record{Result: r}, err
	}
	return Record{}, formatErr("log record kind %#x", kind)
}

func (l *LogReader) full(n int) ([]byte, error) {
	b := make([]byte, n)
	if _, err := io.ReadFull(l.r, b); err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		return nil, fmt.Errorf("stepdesc: read log: %w", err)
	}
	return b, nil
}

func (l *LogReader) preamble() (*Preamble, error) {
	le := binary.LittleEndian
	h, err := l.full(4)
	if err != nil {
		return nil, err
	}
	n := le.Uint32(h)
	if n > maxPreamble {
		return nil, formatErr("preamble of %d bytes, more than %d", n, maxPreamble)
	}
	b, err := l.full(int(n) + 4)
	if err != nil {
		return nil, err
	}
	js := b[:n]
	if got, want := crc32.Checksum(js, castagnoli), le.Uint32(b[n:]); got != want {
		return nil, formatErr("preamble checksum %#x, want %#x", got, want)
	}
	p := new(Preamble)
	if err := json.Unmarshal(js, p); err != nil {
		return nil, formatErr("preamble: %v", err)
	}
	return p, nil
}

func (l *LogReader) result() (*Result, error) {
	le := binary.LittleEndian
	h, err := l.full(16)
	if err != nil {
		return nil, err
	}
	failed, n := le.Uint32(h[8:]), le.Uint32(h[12:])
	if failed > 1 {
		return nil, formatErr("result failed word %d", failed)
	}
	if n > MaxOutputs {
		return nil, formatErr("result of %d tokens, more than %d", n, MaxOutputs)
	}
	b, err := l.full(int(n)*4 + 4)
	if err != nil {
		return nil, err
	}
	sum := crc32.Update(crc32.Checksum(h, castagnoli), castagnoli, b[:n*4])
	if want := le.Uint32(b[n*4:]); sum != want {
		return nil, formatErr("result checksum %#x, want %#x", sum, want)
	}
	r := &Result{StepID: le.Uint64(h), Failed: failed == 1}
	if n > 0 {
		r.Tokens = make([]int32, n)
	}
	for i := range r.Tokens {
		r.Tokens[i] = int32(le.Uint32(b[4*i:]))
	}
	return r, nil
}

// A Log is a LogWriter on a file that rotates when it grows past a size:
// path is the current file, path.1 the one before, up to path.keep. Every
// file starts with the preamble, its Segment counting the rotations.
type Log struct {
	path     string
	maxBytes int64
	keep     int
	pre      Preamble
	f        *os.File
	w        *LogWriter
}

// OpenLog creates the log file at path, keeping at most keep rotated files
// besides it and rotating once a file exceeds maxBytes. A rotation happens
// only between steps, so a file can exceed maxBytes by one step's records.
// OpenLog removes the rotated files (path.1, path.2, ...) an earlier log at
// path left, so a replay of path never reads another run's steps.
//
// WriteStep flushes each step to the file, so a process that dies loses
// at most the step it was writing, which leaves a cut final record that
// [Replay] reports as [Report.Truncated].
func OpenLog(path string, p Preamble, maxBytes int64, keep int) (*Log, error) {
	if maxBytes <= 0 {
		return nil, errors.New("stepdesc: log size limit must be positive")
	}
	if keep < 0 {
		return nil, errors.New("stepdesc: negative rotated file count")
	}
	l := &Log{path: path, maxBytes: maxBytes, keep: keep, pre: p}
	for i := 1; ; i++ {
		err := os.Remove(l.name(i))
		if errors.Is(err, os.ErrNotExist) {
			if i > keep {
				break
			}
			continue
		}
		if err != nil {
			return nil, fmt.Errorf("stepdesc: open log: %w", err)
		}
	}
	if err := l.open(); err != nil {
		return nil, err
	}
	return l, nil
}

func (l *Log) open() error {
	f, err := os.Create(l.path)
	if err != nil {
		return fmt.Errorf("stepdesc: open log: %w", err)
	}
	w, err := NewLogWriter(f, l.pre)
	if err != nil {
		f.Close()
		return err
	}
	l.f, l.w = f, w
	return nil
}

// WriteStep appends one step's descriptor and result and flushes them to
// the file, then rotates the file if it has grown past the limit.
func (l *Log) WriteStep(d *Descriptor, r Result) error {
	if err := l.w.WriteDescriptor(d); err != nil {
		return err
	}
	if err := l.w.WriteResult(r); err != nil {
		return err
	}
	if err := l.w.Flush(); err != nil {
		return err
	}
	if l.w.Size() < l.maxBytes {
		return nil
	}
	return l.rotate()
}

// name returns the name of the log's i'th file: path for 0, path.i after.
func (l *Log) name(i int) string {
	if i == 0 {
		return l.path
	}
	return fmt.Sprintf("%s.%d", l.path, i)
}

func (l *Log) rotate() error {
	if err := l.closeFile(); err != nil {
		return err
	}
	if l.keep == 0 {
		if err := os.Remove(l.path); err != nil {
			return fmt.Errorf("stepdesc: rotate log: %w", err)
		}
	}
	for i := l.keep - 1; i >= 0; i-- {
		if err := os.Rename(l.name(i), l.name(i+1)); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("stepdesc: rotate log: %w", err)
		}
	}
	l.pre.Segment++
	return l.open()
}

func (l *Log) closeFile() error {
	err := l.w.Flush()
	if cerr := l.f.Close(); err == nil && cerr != nil {
		err = fmt.Errorf("stepdesc: close log: %w", cerr)
	}
	return err
}

// Close flushes and closes the current file.
func (l *Log) Close() error { return l.closeFile() }
