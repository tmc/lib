package otlpsendcmd

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// maxLineBytes bounds one JSONL line, matching cudaotlp.ReadSpansJSONL.
const maxLineBytes = 64 << 20

// spanQueue is how many decoded spans may wait for a post. It is large
// enough for several sampled IKET steps (about 15,000 spans each), so the
// reader keeps draining the pipe, and the writer is not stalled, while a
// batch is in flight.
const spanQueue = 1 << 16

// streamSpans reads JSONL spans from r line by line and posts a batch when
// batchSize spans are pending or interval has passed since the last post.
// It returns when r reaches EOF or ctx is done, after posting what is pending.
func streamSpans(ctx context.Context, r io.Reader, s *sender, batchSize int, interval time.Duration, stderr io.Writer) error {
	if batchSize <= 0 {
		batchSize = 1000
	}
	spans := make(chan cudaprof.Span, spanQueue)
	readErr := make(chan error, 1)
	go func() {
		defer close(spans)
		readErr <- readSpanLines(ctx, r, spans)
	}()

	// The final flush runs after an interrupt too, so it must not inherit
	// the cancellation that ended the stream.
	flushCtx := context.WithoutCancel(ctx)
	var pending []cudaprof.Span
	flush := func() error {
		if len(pending) == 0 {
			return nil
		}
		err := s.send(flushCtx, pending)
		fmt.Fprintf(stderr, "otlpsend: batch %d: %d spans, status %d, rejected %d\n",
			s.sum.Batches, len(pending), s.sum.StatusCode, s.sum.SpansRejected)
		pending = nil
		return err
	}

	tick := time.NewTicker(interval)
	defer tick.Stop()
	for {
		select {
		case sp, ok := <-spans:
			if !ok {
				if err := flush(); err != nil {
					return err
				}
				if err := <-readErr; err != nil {
					return err
				}
				if s.sum.SpansSent == 0 {
					return errors.New("otlpsend: input contains 0 spans")
				}
				return nil
			}
			pending = append(pending, sp)
			if len(pending) >= batchSize {
				if err := flush(); err != nil {
					return err
				}
			}
		case <-tick.C:
			if err := flush(); err != nil {
				return err
			}
		case <-ctx.Done():
			// Take what the reader already decoded, then stop.
		drain:
			for {
				select {
				case sp, ok := <-spans:
					if !ok {
						break drain
					}
					pending = append(pending, sp)
				default:
					break drain
				}
			}
			return flush()
		}
	}
}

// readSpanLines decodes one span per non-blank line of r and sends it on out.
func readSpanLines(ctx context.Context, r io.Reader, out chan<- cudaprof.Span) error {
	br := bufio.NewReaderSize(r, 1<<20)
	for n := 1; ; n++ {
		line, err := readLine(br)
		if len(line) > 0 {
			sp, decErr := decodeSpan(line)
			if decErr != nil {
				return fmt.Errorf("otlpsend: read jsonl line %d: %w", n, decErr)
			}
			select {
			case out <- sp:
			case <-ctx.Done():
				return nil
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return fmt.Errorf("otlpsend: read jsonl line %d: %w", n, err)
		}
	}
}

// decodeSpan decodes one JSONL line as cudaotlp.ReadSpansJSONL does.
func decodeSpan(line []byte) (cudaprof.Span, error) {
	dec := json.NewDecoder(bytes.NewReader(line))
	dec.UseNumber()
	var sp cudaprof.Span
	if err := dec.Decode(&sp); err != nil {
		return cudaprof.Span{}, err
	}
	if sp.End < sp.Start {
		return cudaprof.Span{}, fmt.Errorf("%w: span %q end %d < start %d", cudaprof.ErrInvertedStageSpan, sp.Name, sp.End, sp.Start)
	}
	return sp, nil
}

// readLine returns the next line of br without its newline and with
// surrounding space trimmed.
func readLine(br *bufio.Reader) ([]byte, error) {
	var line []byte
	for {
		frag, err := br.ReadSlice('\n')
		line = append(line, frag...)
		if len(line) > maxLineBytes {
			return nil, fmt.Errorf("line longer than %d bytes", maxLineBytes)
		}
		if err == bufio.ErrBufferFull {
			continue
		}
		return bytes.TrimSpace(line), err
	}
}

// A followReader reads a file or FIFO and, at EOF, waits for more data
// instead of returning io.EOF. A FIFO reaches EOF each time its last writer
// closes it (llama-infer opens and closes its -serve-iket-otlp-out once per
// sampled step), so it is reopened, which blocks until the next writer.
// A regular file is polled for growth, like tail -F: if the path comes to
// name another file (rotation), reading moves to that file from its start,
// and if the file shrinks below the read offset (truncation), reading
// restarts at offset 0. A truncation that regrows the file past the offset
// between two polls goes unnoticed. Read returns io.EOF only once ctx is
// done.
type followReader struct {
	ctx  context.Context
	path string
	fifo bool
	poll time.Duration

	mu     sync.Mutex
	f      *os.File // nil between a FIFO's close and reopen
	closed bool
}

func openFollow(ctx context.Context, path string) (*followReader, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("otlpsend: follow %s: %w", path, err)
	}
	r := &followReader{
		ctx:  ctx,
		path: path,
		fifo: fi.Mode()&os.ModeNamedPipe != 0,
		poll: 100 * time.Millisecond,
	}
	if err := r.open(); err != nil {
		return nil, err
	}
	return r, nil
}

// open opens r.path. For a FIFO it blocks until a writer opens the other end
// or ctx is done.
func (r *followReader) open() error {
	type result struct {
		f   *os.File
		err error
	}
	c := make(chan result, 1)
	go func() {
		f, err := os.Open(r.path)
		c <- result{f, err}
	}()
	select {
	case res := <-c:
		if res.err != nil {
			return fmt.Errorf("otlpsend: follow %s: %w", r.path, res.err)
		}
		r.mu.Lock()
		defer r.mu.Unlock()
		if r.closed {
			res.f.Close()
			return io.EOF
		}
		r.f = res.f
		return nil
	case <-r.ctx.Done():
		// The open completes when a writer arrives; close what it returns.
		go func() {
			if res := <-c; res.f != nil {
				res.f.Close()
			}
		}()
		return io.EOF
	}
}

func (r *followReader) Read(p []byte) (int, error) {
	for {
		if r.ctx.Err() != nil {
			return 0, io.EOF
		}
		r.mu.Lock()
		f := r.f
		r.mu.Unlock()
		if f == nil {
			return 0, io.EOF
		}
		n, err := f.Read(p)
		if n > 0 || (err != nil && err != io.EOF) {
			return n, err
		}
		if r.fifo {
			r.mu.Lock()
			if r.f == f {
				r.f = nil
			}
			r.mu.Unlock()
			f.Close()
			if err := r.open(); err != nil {
				return 0, err
			}
			continue
		}
		moved, err := r.rewind(f)
		if err != nil {
			return 0, err
		}
		if moved {
			continue
		}
		select {
		case <-time.After(r.poll):
		case <-r.ctx.Done():
			return 0, io.EOF
		}
	}
}

// rewind handles a regular file f at EOF. If r.path now names another
// file, it makes that file current; if f is shorter than the read offset,
// it seeks f to its start. It reports whether it did either.
func (r *followReader) rewind(f *os.File) (bool, error) {
	cur, err := f.Stat()
	if err != nil {
		return false, fmt.Errorf("otlpsend: follow %s: %w", r.path, err)
	}
	if fi, err := os.Stat(r.path); err == nil && !os.SameFile(fi, cur) {
		nf, err := os.Open(r.path)
		if err != nil {
			return false, nil // moved again since the stat; retry at the next poll
		}
		r.mu.Lock()
		if r.closed {
			r.mu.Unlock()
			nf.Close()
			return false, io.EOF
		}
		r.f = nf
		r.mu.Unlock()
		f.Close()
		return true, nil
	}
	off, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		return false, fmt.Errorf("otlpsend: follow %s: %w", r.path, err)
	}
	if cur.Size() >= off {
		return false, nil
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return false, fmt.Errorf("otlpsend: follow %s: %w", r.path, err)
	}
	return true, nil
}

// Close closes the open file. It may be called while Read is blocked.
func (r *followReader) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.closed = true
	if r.f == nil {
		return nil
	}
	f := r.f
	r.f = nil
	return f.Close()
}
