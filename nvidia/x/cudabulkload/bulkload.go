package cudabulkload

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"sync"
	"time"
	"unsafe"
)

// A Range is one run of file bytes and the place in device memory it goes.
type Range struct {
	// Name labels the range in errors and records. When the ranges come
	// from a checkpoint it is the tensor name. It may be empty.
	Name string `json:"name,omitempty"`
	// File is the path of the file to read.
	File string `json:"file"`
	// Offset is the offset in File of the first byte.
	Offset int64 `json:"offset"`
	// Len is the number of bytes.
	Len int64 `json:"len"`
	// Dst is the offset in the device destination of the first byte.
	Dst int64 `json:"dst"`
}

// A Device is a destination: a run of device memory addressed by offset.
// [Memory] is the CUDA implementation. Its methods may be called from
// several goroutines at once.
type Device interface {
	// Size returns the size of the destination in bytes.
	Size() int64
	// AllocBuffer returns a host staging buffer of n bytes whose address is
	// a multiple of [Align].
	AllocBuffer(n int) (Buffer, error)
	// Write starts a copy of the first n bytes of b to offset off. The
	// caller leaves b alone until the Pending has been waited for.
	Write(b Buffer, n int, off int64) (Pending, error)
	// ReadAt copies device bytes at offset off to p, for verification.
	ReadAt(p []byte, off int64) (int, error)
}

// A Buffer is a host staging buffer from [Device.AllocBuffer].
type Buffer interface {
	Bytes() []byte
	Free() error
}

// A Pending is a copy that has been started.
type Pending interface {
	// Wait returns once the bytes are in device memory. It cannot be
	// interrupted, because a started device copy cannot be.
	Wait() error
}

// A Backend names a way of moving file bytes to the device.
type Backend string

const (
	// Buffered reads through the page cache with one reader and one
	// staging buffer, and copies each chunk before reading the next.
	Buffered Backend = "buffered"
	// Direct reads with O_DIRECT from Options.Readers goroutines into a
	// ring of Options.Buffers staging buffers and copies asynchronously.
	Direct Backend = "direct"
	// CuFile reads with cuFile straight into device memory. The device
	// must be a [FileDevice].
	CuFile Backend = "cufile"
)

// A Verify says how much of a load is checked against the device.
type Verify string

const (
	// VerifyAll reads every loaded byte back from the device and compares
	// it with a second read of the file. It costs one more pass over the
	// files, a device-to-host copy of every byte and a SHA-256 of them.
	VerifyAll Verify = "all"
	// VerifySample checks Options.Windows windows of [Window] bytes in
	// each range: the first, the last and others at fixed pseudo-random
	// offsets. A range no longer than its windows is checked whole.
	VerifySample Verify = "sample"
	// VerifyNone checks nothing. The result is labelled unverified and
	// reports no rate.
	VerifyNone Verify = "none"
)

const (
	// Align is the alignment of offsets, lengths and buffer addresses in
	// O_DIRECT reads. It is a multiple of every logical block size in use.
	Align = 4096
	// Window is the size of one VerifySample window.
	Window = 1 << 20
)

// Options configure [Load]. The zero value loads with the Buffered backend
// and verifies every byte.
type Options struct {
	// Backend is the backend. The default is Buffered.
	Backend Backend
	// Verify is the verification. The default is VerifyAll.
	Verify Verify
	// Chunk is the size of a staging buffer and the largest single read,
	// a multiple of Align. The default is 16 MiB.
	Chunk int
	// Readers is the number of reading goroutines of the Direct backend
	// and of verifying goroutines. The default is 4.
	Readers int
	// Buffers is the number of staging buffers in the Direct backend's
	// ring, at least Readers. A reader with no free buffer waits for a
	// copy to finish. The default is twice Readers.
	Buffers int
	// Windows is the number of windows per range under VerifySample. The
	// default is 8.
	Windows int
	// Progress, if not nil, is called once per range, in the order of the
	// ranges, when every byte of the range and of all ranges before it is
	// in device memory. It is called from one goroutine at a time.
	Progress func(i int, r Range)

	open func(name string, direct bool) (file, error) // for tests
}

// A file is a source file. Size is checked once before any read.
type file interface {
	io.ReaderAt
	io.Closer
	Size() (int64, error)
}

type osFile struct{ *os.File }

func (f osFile) Size() (int64, error) {
	fi, err := f.Stat()
	if err != nil {
		return 0, err
	}
	return fi.Size(), nil
}

func openOS(name string, direct bool) (file, error) {
	if direct {
		f, err := openDirect(name)
		if err != nil {
			return nil, err
		}
		return osFile{f}, nil
	}
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	return osFile{f}, nil
}

func (o *Options) defaults() error {
	if o.Backend == "" {
		o.Backend = Buffered
	}
	if o.Verify == "" {
		o.Verify = VerifyAll
	}
	if o.Chunk == 0 {
		o.Chunk = 16 << 20
	}
	if o.Readers == 0 {
		o.Readers = 4
	}
	if o.Buffers == 0 {
		o.Buffers = 2 * o.Readers
	}
	if o.Windows == 0 {
		o.Windows = 8
	}
	if o.open == nil {
		o.open = openOS
	}
	switch o.Backend {
	case Buffered, Direct, CuFile:
	default:
		return fmt.Errorf("unknown backend %q", o.Backend)
	}
	switch o.Verify {
	case VerifyAll, VerifySample, VerifyNone:
	default:
		return fmt.Errorf("unknown verification %q", o.Verify)
	}
	if o.Chunk < Align || o.Chunk%Align != 0 {
		return fmt.Errorf("chunk of %d bytes is not a positive multiple of %d", o.Chunk, Align)
	}
	if o.Readers < 1 || o.Buffers < o.Readers || o.Windows < 2 {
		return fmt.Errorf("need at least 1 reader, as many buffers as readers and 2 windows: have %d, %d, %d", o.Readers, o.Buffers, o.Windows)
	}
	return nil
}

// Load copies each range from its file to dev and then verifies the load as
// opt.Verify says. It returns when every started copy has finished and
// every staging buffer is freed, whether it succeeds, fails or is cancelled.
//
// Before reading anything Load checks the ranges: none may be negative, run
// past the end of its file or of the device, or overlap another range's
// destination. A read that returns fewer bytes than asked is an error
// naming the file and offset; Load never zero-fills.
//
// Cancelling ctx stops the load between chunks. Copies already started are
// waited for, and Load returns the context's error with no result.
//
// If the load succeeds and verification fails, Load returns the result,
// with Verified false, and a [*MismatchError].
func Load(ctx context.Context, dev Device, ranges []Range, opt Options) (*Result, error) {
	if err := opt.defaults(); err != nil {
		return nil, fmt.Errorf("cudabulkload: %w", err)
	}
	src := &sources{open: opt.open, files: make(map[string]*source)}
	defer src.close()
	if err := check(dev, ranges, src); err != nil {
		return nil, fmt.Errorf("cudabulkload: %w", err)
	}
	res := &Result{Backend: opt.Backend, Verify: opt.Verify, Ranges: make([]RangeResult, len(ranges))}
	for i, r := range ranges {
		res.Ranges[i].Range = r
		res.Bytes += r.Len
	}

	start := time.Now()
	var err error
	switch opt.Backend {
	case Buffered:
		res.Mode = "buffered"
		err = stage(ctx, dev, ranges, src, opt, 1, 1, false)
	case Direct:
		res.Mode, res.ModeEvidence = src.direct(ranges)
		err = stage(ctx, dev, ranges, src, opt, opt.Readers, opt.Buffers, true)
	case CuFile:
		res.Mode, res.ModeEvidence, err = loadCuFile(ctx, dev, ranges, opt)
	}
	res.Seconds = time.Since(start).Seconds()
	if err != nil {
		return nil, fmt.Errorf("cudabulkload: %s: %w", opt.Backend, err)
	}
	if opt.Verify == VerifyNone {
		return res, nil
	}
	start = time.Now()
	err = verify(ctx, dev, src, opt, res)
	res.VerifySeconds = time.Since(start).Seconds()
	if err != nil {
		var m *MismatchError
		if errors.As(err, &m) {
			return res, fmt.Errorf("cudabulkload: %w", err)
		}
		return nil, fmt.Errorf("cudabulkload: verify: %w", err)
	}
	res.Verified = true
	return res, nil
}

// check validates ranges against their files and the device.
func check(dev Device, ranges []Range, src *sources) error {
	size := dev.Size()
	for i, r := range ranges {
		if r.Offset < 0 || r.Len < 0 || r.Dst < 0 {
			return fmt.Errorf("%s has a negative offset, length or destination", label(i, r))
		}
		if r.Dst > size || r.Len > size-r.Dst {
			return fmt.Errorf("%s: destination [%d, %d) is outside a device of %d bytes", label(i, r), r.Dst, r.Dst+r.Len, size)
		}
		s, err := src.get(r.File)
		if err != nil {
			return fmt.Errorf("%s: %w", label(i, r), err)
		}
		if r.Offset > s.size || r.Len > s.size-r.Offset {
			return fmt.Errorf("%s: bytes [%d, %d) are outside %s of %d bytes", label(i, r), r.Offset, r.Offset+r.Len, r.File, s.size)
		}
	}
	order := make([]int, 0, len(ranges))
	for i, r := range ranges {
		if r.Len > 0 {
			order = append(order, i)
		}
	}
	slices.SortFunc(order, func(a, b int) int {
		if ranges[a].Dst < ranges[b].Dst {
			return -1
		}
		if ranges[a].Dst > ranges[b].Dst {
			return 1
		}
		return a - b
	})
	for k := 1; k < len(order); k++ {
		a, b := order[k-1], order[k]
		if ranges[a].Dst+ranges[a].Len > ranges[b].Dst {
			return fmt.Errorf("%s and %s overlap in the device", label(a, ranges[a]), label(b, ranges[b]))
		}
	}
	return nil
}

func label(i int, r Range) string {
	if r.Name != "" {
		return fmt.Sprintf("range %d (%s)", i, r.Name)
	}
	return fmt.Sprintf("range %d", i)
}

// sources holds the open files of a load, one buffered descriptor per path
// and, for the Direct backend, one O_DIRECT descriptor.
type sources struct {
	open  func(string, bool) (file, error)
	mu    sync.Mutex
	files map[string]*source
}

type source struct {
	name      string
	size      int64
	buffered  file
	direct    file  // nil if not opened or unavailable
	directErr error // why direct is nil after an attempt
}

func (s *sources) get(name string) (*source, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if f := s.files[name]; f != nil {
		return f, nil
	}
	f, err := s.open(name, false)
	if err != nil {
		return nil, err
	}
	size, err := f.Size()
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("size of %s: %w", name, err)
	}
	src := &source{name: name, size: size, buffered: f}
	s.files[name] = src
	return src, nil
}

// direct opens an O_DIRECT descriptor for each file of ranges and reports
// the mode the Direct backend will run in.
func (s *sources) direct(ranges []Range) (mode, evidence string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var opened, failed int
	for _, r := range ranges {
		src := s.files[r.File]
		if src.direct != nil || src.directErr != nil {
			continue
		}
		f, err := s.open(r.File, true)
		if err != nil {
			src.directErr = err
			failed++
			if evidence == "" {
				evidence = fmt.Sprintf("open %s with O_DIRECT: %v", r.File, err)
			}
			continue
		}
		src.direct = f
		opened++
	}
	switch {
	case failed == 0:
		return "o_direct", ""
	case opened == 0:
		return "buffered, O_DIRECT unavailable", evidence
	}
	return "mixed o_direct and buffered", evidence
}

func (s *sources) close() {
	for _, f := range s.files {
		f.buffered.Close()
		if f.direct != nil {
			f.direct.Close()
		}
	}
}

// read fills p from offset off. An aligned read goes to the O_DIRECT
// descriptor when there is one; whatever that leaves unread, and every
// unaligned read, goes through the page cache.
func (s *source) read(p []byte, off int64, direct bool) error {
	n := 0
	var err error
	if direct && s.direct != nil && aligned(p, off) {
		n, err = s.direct.ReadAt(p, off)
	}
	if n < len(p) {
		var m int
		m, err = s.buffered.ReadAt(p[n:], off+int64(n))
		n += m
	}
	if n == len(p) {
		return nil
	}
	if err == nil || err == io.EOF {
		err = io.ErrUnexpectedEOF
	}
	return fmt.Errorf("read %s at offset %d: got %d of %d bytes: %w", s.name, off, n, len(p), err)
}

func aligned(p []byte, off int64) bool {
	return len(p) > 0 && off%Align == 0 && len(p)%Align == 0 && uintptr(unsafe.Pointer(&p[0]))%Align == 0
}

// A piece is one read and one copy: at most a chunk of one range.
type piece struct {
	ri       int
	off, dst int64
	n        int
}

// pieces calls yield for each piece of r until yield reports false. A
// range is cut at multiples of Align in the file, so that all but an
// unaligned head and tail can be read with O_DIRECT.
func pieces(ri int, r Range, chunk int, yield func(piece) bool) bool {
	off, end := r.Offset, r.Offset+r.Len
	for off < end {
		n := int64(chunk)
		if head := off % Align; head != 0 {
			n = Align - head
		} else if end-off < Align {
			n = end - off
		} else if n > (end-off)/Align*Align {
			n = (end - off) / Align * Align
		}
		n = min(n, end-off)
		if !yield(piece{ri: ri, off: off, dst: r.Dst + off - r.Offset, n: int(n)}) {
			return false
		}
		off += n
	}
	return true
}

type flight struct {
	p   Pending
	buf Buffer
	piece
}

// stage runs the reading backends: readers goroutines read pieces into a
// ring of nbuf staging buffers and start a copy of each; one goroutine
// waits for the copies in the order they were started and returns their
// buffers to the ring.
func stage(ctx context.Context, dev Device, ranges []Range, src *sources, opt Options, readers, nbuf int, direct bool) (err error) {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)

	ring := make(chan Buffer, nbuf)
	defer func() {
		close(ring)
		for b := range ring {
			if ferr := b.Free(); ferr != nil && err == nil {
				err = fmt.Errorf("free staging buffer: %w", ferr)
			}
		}
	}()
	for range nbuf {
		b, err := dev.AllocBuffer(opt.Chunk)
		if err != nil {
			return fmt.Errorf("allocate staging buffer: %w", err)
		}
		ring <- b
		if p := b.Bytes(); len(p) < opt.Chunk || uintptr(unsafe.Pointer(&p[0]))%Align != 0 {
			return fmt.Errorf("staging buffer is not %d bytes aligned to %d", opt.Chunk, Align)
		}
	}

	work := make(chan piece)
	go func() {
		defer close(work)
		for i, r := range ranges {
			ok := pieces(i, r, opt.Chunk, func(p piece) bool {
				select {
				case work <- p:
					return true
				case <-ctx.Done():
					return false
				}
			})
			if !ok {
				return
			}
		}
	}()

	// Every buffer is in the ring, held by a reader or in a flight, so
	// flights never holds more than nbuf and a send to it never blocks.
	flights := make(chan flight, nbuf)
	var wg sync.WaitGroup
	for range readers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range work {
				if ctx.Err() != nil {
					return
				}
				var buf Buffer
				select {
				case buf = <-ring:
				case <-ctx.Done():
					return
				}
				s := src.files[ranges[p.ri].File]
				err := s.read(buf.Bytes()[:p.n], p.off, direct)
				var pend Pending
				if err == nil {
					pend, err = dev.Write(buf, p.n, p.dst)
					if err != nil {
						err = fmt.Errorf("copy %s to device offset %d: %w", label(p.ri, ranges[p.ri]), p.dst, err)
					}
				}
				if pend != nil {
					flights <- flight{pend, buf, p}
				} else {
					ring <- buf
				}
				if err != nil {
					cancel(err)
					return
				}
			}
		}()
	}

	landed := make(chan struct{})
	go func() {
		defer close(landed)
		left := make([]int64, len(ranges))
		for i, r := range ranges {
			left[i] = r.Len
		}
		next := 0
		report := func() {
			for next < len(ranges) && left[next] == 0 {
				if opt.Progress != nil && context.Cause(ctx) == nil {
					opt.Progress(next, ranges[next])
				}
				next++
			}
		}
		report()
		for f := range flights {
			err := f.p.Wait()
			ring <- f.buf
			if err != nil {
				cancel(fmt.Errorf("copy %s to device offset %d: %w", label(f.ri, ranges[f.ri]), f.dst, err))
				continue
			}
			left[f.ri] -= int64(f.n)
			report()
		}
	}()

	wg.Wait()
	close(flights)
	<-landed
	for range work { // release the producer
	}
	return context.Cause(ctx)
}
