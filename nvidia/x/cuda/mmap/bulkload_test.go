package mmap

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// fakeDevice is device memory in a byte slice. A Write copies at Wait, as
// an asynchronous copy does, so a staging buffer reused before its copy
// has been waited for delivers the wrong bytes.
type fakeDevice struct {
	mu      sync.Mutex
	mem     []byte
	live    int // staging buffers allocated and not freed
	peak    int
	flying  int // copies started and not waited for
	writes  int
	closed  atomic.Bool
	delay   time.Duration
	flip    int64 // device offset whose byte is corrupted on arrival, or -1
	started chan struct{}
	afterN  int                    // close started after this many writes
	landed  func(off int64, n int) // called under mu when a copy lands
}

func newFake(size int) *fakeDevice {
	d := &fakeDevice{mem: bytes.Repeat([]byte{0xEE}, size), flip: -1}
	return d
}

func (d *fakeDevice) Size() int64 { return int64(len(d.mem)) }

type fakeBuffer struct {
	d    *fakeDevice
	p    []byte
	free bool
}

func (b *fakeBuffer) Bytes() []byte { return b.p }
func (b *fakeBuffer) Free() error {
	b.d.mu.Lock()
	defer b.d.mu.Unlock()
	if b.free {
		return errors.New("double free")
	}
	b.free = true
	b.d.live--
	return nil
}

func (d *fakeDevice) AllocBuffer(n int) (Buffer, error) {
	raw := make([]byte, n+Align)
	skip := (Align - int(uintptr(unsafe.Pointer(&raw[0]))%Align)) % Align
	d.mu.Lock()
	defer d.mu.Unlock()
	d.live++
	d.peak = max(d.peak, d.live)
	return &fakeBuffer{d: d, p: raw[skip : skip+n : skip+n]}, nil
}

type fakePending struct {
	d   *fakeDevice
	b   *fakeBuffer
	n   int
	off int64
}

func (d *fakeDevice) Write(b Buffer, n int, off int64) (Pending, error) {
	if d.closed.Load() {
		panic("Write after Load returned")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.flying++
	d.writes++
	if d.started != nil && d.writes == d.afterN {
		close(d.started)
	}
	return &fakePending{d, b.(*fakeBuffer), n, off}, nil
}

func (p *fakePending) Wait() error {
	time.Sleep(p.d.delay)
	p.d.mu.Lock()
	defer p.d.mu.Unlock()
	copy(p.d.mem[p.off:], p.b.p[:p.n])
	if f := p.d.flip; f >= p.off && f < p.off+int64(p.n) {
		p.d.mem[f] ^= 0x40
	}
	p.d.flying--
	if p.d.landed != nil {
		p.d.landed(p.off, p.n)
	}
	return nil
}

func (d *fakeDevice) ReadAt(p []byte, off int64) (int, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return copy(p, d.mem[off:]), nil
}

// pattern returns n bytes that differ between files and between offsets.
func pattern(seed, n int) []byte {
	p := make([]byte, n)
	x := uint32(seed)*2654435761 + 1
	for i := range p {
		x = x*1664525 + 1013904223
		p[i] = byte(x >> 24)
	}
	return p
}

func writeTemp(t *testing.T, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	writeFile(t, path, data)
	return path
}

func writeFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

// strictDirect is an O_DIRECT descriptor as the kernel treats one: a read
// whose offset, length or buffer is unaligned fails with EINVAL.
type strictDirect struct {
	file
	reads *atomic.Int64
}

func (f strictDirect) ReadAt(p []byte, off int64) (int, error) {
	if !aligned(p, off) {
		return 0, syscall.EINVAL
	}
	f.reads.Add(int64(len(p)))
	return f.file.ReadAt(p, off)
}

func strictOpen(direct, buffered *atomic.Int64) func(string, bool) (file, error) {
	return func(name string, d bool) (file, error) {
		f, err := openOS(name, false)
		if err != nil {
			return nil, err
		}
		if d {
			return strictDirect{f, direct}, nil
		}
		return countFile{f, buffered}, nil
	}
}

type countFile struct {
	file
	reads *atomic.Int64
}

func (f countFile) ReadAt(p []byte, off int64) (int, error) {
	f.reads.Add(int64(len(p)))
	return f.file.ReadAt(p, off)
}

func TestLoad(t *testing.T) {
	a := pattern(1, 300_000)
	b := pattern(2, 70_001)
	fa, fb := writeTemp(t, "a", a), writeTemp(t, "b", b)
	ranges := []Range{
		{Name: "aligned", File: fa, Offset: 8192, Len: 65536, Dst: 4096},
		{Name: "unaligned", File: fa, Offset: 100_001, Len: 150_003, Dst: 200_000},
		{Name: "empty", File: fb, Offset: 5, Len: 0, Dst: 0},
		{Name: "inside-a-block", File: fb, Offset: 4097, Len: 100, Dst: 0},
		{Name: "whole", File: fb, Offset: 0, Len: int64(len(b)), Dst: 100_000},
	}
	src := map[string][]byte{fa: a, fb: b}
	want := bytes.Repeat([]byte{0xEE}, 400_000)
	for _, r := range ranges {
		copy(want[r.Dst:], src[r.File][r.Offset:r.Offset+r.Len])
	}
	for _, tt := range []struct {
		name string
		opt  Options
		mode string
	}{
		{"buffered", Options{Backend: Buffered, Chunk: 8192}, "buffered"},
		{"direct", Options{Backend: Direct, Chunk: 8192, Readers: 3, Buffers: 5}, "o_direct"},
		{"direct one buffer", Options{Backend: Direct, Chunk: 4096, Readers: 1, Buffers: 1}, "o_direct"},
		{"direct sample", Options{Backend: Direct, Verify: VerifySample, Chunk: 64 << 10}, "o_direct"},
		{"mmap", Options{Backend: Mmap, Chunk: 8192, Readers: 3, Buffers: 5}, "mmap"},
		{"mmap one buffer", Options{Backend: Mmap, Chunk: 4096, Readers: 1, Buffers: 1}, "mmap"},
		{"default", Options{}, "buffered"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dev := newFake(len(want))
			dev.delay = 50 * time.Microsecond
			var direct, buffered atomic.Int64
			tt.opt.open = strictOpen(&direct, &buffered)
			res, err := Load(context.Background(), dev, ranges, tt.opt)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(dev.mem, want) {
				t.Fatal("device contents differ from the ranges")
			}
			if res.Mode != tt.mode || !res.Verified || res.Bytes != 65536+150_003+100+int64(len(b)) || res.VerifiedBytes != res.Bytes {
				t.Errorf("result = %+v", res)
			}
			if _, ok := res.Rate(); !ok {
				t.Error("no rate for a verified load")
			}
			for i, rr := range res.Ranges {
				sum := sha256.Sum256(src[rr.File][rr.Offset : rr.Offset+rr.Len])
				if rr.Range != ranges[i] || (rr.Len > 0 && rr.SHA256 != hex.EncodeToString(sum[:])) {
					t.Errorf("range %d = %+v", i, rr)
				}
			}
			if dev.live != 0 || dev.flying != 0 {
				t.Errorf("%d buffers live and %d copies in flight after Load", dev.live, dev.flying)
			}
			if tt.opt.Backend == Direct {
				// Every whole block of a range is read with O_DIRECT; only
				// the ragged ends go through the page cache.
				var wantDirect int64
				for _, r := range ranges {
					lo, hi := (r.Offset+Align-1)/Align*Align, (r.Offset+r.Len)/Align*Align
					wantDirect += max(0, hi-lo)
				}
				if got := direct.Load(); got != wantDirect {
					t.Errorf("O_DIRECT read %d bytes, want %d", got, wantDirect)
				}
				if dev.peak != tt.opt.withDefaults().Buffers {
					t.Errorf("ring held %d buffers, want %d", dev.peak, tt.opt.withDefaults().Buffers)
				}
			} else if tt.opt.Backend == Mmap {
				// The load copies from the mapping; only verification reads
				// the files through the page cache.
				if direct.Load() != 0 || buffered.Load() != res.Bytes || dev.peak != tt.opt.withDefaults().Buffers {
					t.Errorf("mmap backend read %d bytes with O_DIRECT and %d buffered and used %d buffers", direct.Load(), buffered.Load(), dev.peak)
				}
			} else if direct.Load() != 0 || dev.peak != 1 {
				t.Errorf("buffered backend read %d bytes with O_DIRECT and used %d buffers", direct.Load(), dev.peak)
			}
		})
	}
}

func (o Options) withDefaults() Options {
	o.defaults()
	return o
}

func TestLoadRefuses(t *testing.T) {
	f := writeTemp(t, "f", pattern(3, 10_000))
	for _, tt := range []struct {
		name   string
		ranges []Range
		opt    Options
		want   string
	}{
		{"negative offset", []Range{{File: f, Offset: -1, Len: 1}}, Options{}, "range 0 has a negative"},
		{"negative length", []Range{{File: f, Len: -1}}, Options{}, "range 0 has a negative"},
		{"past end of file", []Range{{Name: "w", File: f, Offset: 9_000, Len: 1_001}}, Options{}, "range 0 (w): bytes [9000, 10001) are outside " + f + " of 10000 bytes"},
		{"offset past end of file", []Range{{File: f, Offset: 10_001, Len: 0}}, Options{}, "are outside"},
		{"past end of device", []Range{{File: f, Len: 2, Dst: 19_999}}, Options{}, "destination [19999, 20001) is outside a device of 20000 bytes"},
		{"overlap", []Range{{File: f, Len: 100, Dst: 50}, {File: f, Len: 10, Dst: 500}, {Name: "x", File: f, Offset: 7, Len: 60, Dst: 149}}, Options{}, "range 0 and range 2 (x) overlap in the device"},
		{"missing file", []Range{{File: f + ".absent", Len: 1}}, Options{}, "no such file"},
		{"backend", []Range{{File: f, Len: 1}}, Options{Backend: "nfs"}, `unknown backend "nfs"`},
		{"verify", []Range{{File: f, Len: 1}}, Options{Verify: "some"}, `unknown verification "some"`},
		{"chunk", []Range{{File: f, Len: 1}}, Options{Chunk: 5000}, "not a positive multiple of 4096"},
		{"buffers", []Range{{File: f, Len: 1}}, Options{Readers: 4, Buffers: 2}, "as many buffers as readers"},
		{"cufile without a file device", []Range{{File: f, Len: 1}}, Options{Backend: CuFile}, "cannot read files into its memory"},
		{"cufile inspect", []Range{{File: f, Len: 1}}, Options{Backend: CuFile, Inspect: func(Range, int64, []byte) error { return nil }}, "cufile backend cannot inspect"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dev := newFake(20_000)
			res, err := Load(context.Background(), dev, tt.ranges, tt.opt)
			if err == nil || !strings.Contains(err.Error(), tt.want) || res != nil {
				t.Fatalf("Load = %v, %v; want an error containing %q", res, err, tt.want)
			}
			if dev.writes != 0 {
				t.Errorf("%d copies were started for a refused load", dev.writes)
			}
		})
	}
	// Adjacent ranges do not overlap.
	if _, err := Load(context.Background(), newFake(200), []Range{{File: f, Len: 100, Dst: 100}, {File: f, Len: 100}}, Options{}); err != nil {
		t.Errorf("adjacent ranges: %v", err)
	}
}

// TestProgressOrder checks that ranges are reported in the order given,
// each only when it and all before it are in the device, even when the
// second range lands before the first.
func TestProgressOrder(t *testing.T) {
	data := pattern(4, 1<<20)
	f := writeTemp(t, "f", data)
	var ranges []Range
	off := int64(0)
	for i := range 12 {
		n := int64(120_000 - 9_000*i)
		ranges = append(ranges, Range{Name: fmt.Sprint(i), File: f, Offset: off, Len: n, Dst: off})
		off += n
	}
	dev := newFake(len(data))
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	// Hold the last piece of the first range until every piece of the
	// second has landed. The other readers can keep making progress.
	second := make(chan struct{})
	left := ranges[1].Len
	dev.landed = func(off int64, n int) {
		r := ranges[1]
		if off >= r.Dst && off < r.Dst+r.Len {
			left -= int64(n)
			if left == 0 {
				close(second)
			}
		}
	}
	var got []int
	opt := Options{Backend: Direct, Chunk: 4096, Readers: 8, Buffers: 16, Verify: VerifyNone}
	opt.open = func(name string, direct bool) (file, error) {
		return openOS(name, false)
	}
	opt.Inspect = func(r Range, off int64, b []byte) error {
		if r == ranges[0] && off+int64(len(b)) == r.Len {
			select {
			case <-second:
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		return nil
	}
	opt.Progress = func(i int, r Range) {
		if r != ranges[i] {
			t.Errorf("Progress(%d) got range %+v", i, r)
		}
		dev.mu.Lock()
		ok := bytes.Equal(dev.mem[:r.Dst+r.Len], data[:r.Dst+r.Len])
		if i == 0 {
			r := ranges[1]
			if !bytes.Equal(dev.mem[r.Dst:r.Dst+r.Len], data[r.Dst:r.Dst+r.Len]) {
				t.Error("the second range did not land before the first")
			}
		}
		dev.mu.Unlock()
		if !ok {
			t.Errorf("range %d reported before it and its predecessors were in the device", i)
		}
		got = append(got, i)
	}
	if _, err := Load(ctx, dev, ranges, opt); err != nil {
		t.Fatal(err)
	}
	want := make([]int, len(ranges))
	for i := range want {
		want[i] = i
	}
	if !slices.Equal(got, want) {
		t.Errorf("Progress order = %v, want %v", got, want)
	}
}

// shortFile returns at most max bytes per read, and optionally claims a
// size it does not have.
type shortFile struct {
	file
	max   int
	nilOK bool
	size  int64
}

func (f shortFile) ReadAt(p []byte, off int64) (int, error) {
	if f.max > 0 && len(p) > f.max {
		n, err := f.file.ReadAt(p[:f.max], off)
		if err == nil && !f.nilOK {
			err = io.ErrNoProgress
		}
		return n, err
	}
	return f.file.ReadAt(p, off)
}

func (f shortFile) Size() (int64, error) {
	if f.size != 0 {
		return f.size, nil
	}
	return f.file.Size()
}

func TestShortRead(t *testing.T) {
	data := pattern(5, 40_000)
	f := writeTemp(t, "f", data)
	ranges := []Range{{Name: "r", File: f, Offset: 4096, Len: 30_000, Dst: 0}}
	for _, tt := range []struct {
		name    string
		backend Backend
		wrap    func(f file, direct bool) file
		want    string // "" means the load must succeed
	}{
		{"buffered read returns fewer bytes and an error", Buffered,
			func(f file, direct bool) file { return shortFile{file: f, max: 1000} },
			"read " + f + " at offset 4096: got 1000 of 8192 bytes: multiple Read calls return no data or error"},
		{"buffered read returns fewer bytes and nil", Buffered,
			func(f file, direct bool) file { return shortFile{file: f, max: 1000, nilOK: true} },
			"read " + f + " at offset 4096: got 1000 of 8192 bytes: unexpected EOF"},
		{"file shorter than its size", Direct,
			func(f file, direct bool) file { return shortFile{file: f, size: 100_000} },
			""},
		{"direct read returns fewer bytes", Direct,
			func(f file, direct bool) file {
				if direct {
					return shortFile{file: f, max: 4096, nilOK: true}
				}
				return f
			},
			""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dev := newFake(100_000)
			opt := Options{Backend: tt.backend, Chunk: 8192}
			opt.open = func(name string, direct bool) (file, error) {
				f, err := openOS(name, false)
				if err != nil {
					return nil, err
				}
				return tt.wrap(f, direct), nil
			}
			res, err := Load(context.Background(), dev, ranges, opt)
			if tt.want == "" {
				if err != nil || !bytes.Equal(dev.mem[:30_000], data[4096:34_096]) {
					t.Fatalf("Load = %v, %v", res, err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) || res != nil {
				t.Fatalf("Load = %v, %v; want an error containing %q", res, err, tt.want)
			}
			if dev.live != 0 || dev.flying != 0 {
				t.Errorf("%d buffers live and %d copies in flight after a failed load", dev.live, dev.flying)
			}
		})
	}
	// A file truncated after its size was checked: the read meets EOF.
	t.Run("truncated", func(t *testing.T) {
		dev := newFake(100_000)
		opt := Options{Backend: Direct, Chunk: 8192}
		opt.open = func(name string, direct bool) (file, error) {
			f, err := openOS(name, false)
			return shortFile{file: f, size: 100_000}, err
		}
		_, err := Load(context.Background(), dev, []Range{{File: f, Offset: 32_768, Len: 8192}}, opt)
		want := "read " + f + " at offset 32768: got 7232 of 8192 bytes: unexpected EOF"
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("Load error = %v, want one containing %q", err, want)
		}
	})
}

// TestCancel checks that a cancelled load returns the context's error with
// every staging buffer freed, no copy in flight, no goroutine left and no
// copy started afterwards.
func TestCancel(t *testing.T) {
	data := pattern(6, 4<<20)
	f := writeTemp(t, "f", data)
	for _, backend := range []Backend{Buffered, Direct, Mmap} {
		t.Run(string(backend), func(t *testing.T) {
			before := runtime.NumGoroutine()
			dev := newFake(len(data))
			dev.delay = time.Millisecond
			dev.started = make(chan struct{})
			dev.afterN = 5
			ctx, cancel := context.WithCancel(context.Background())
			go func() {
				<-dev.started
				cancel()
			}()
			called := 0
			opt := Options{Backend: backend, Chunk: 4096, Readers: 4, Buffers: 8, Progress: func(int, Range) { called++ }}
			res, err := Load(ctx, dev, []Range{{File: f, Len: int64(len(data))}}, opt)
			dev.closed.Store(true)
			if !errors.Is(err, context.Canceled) || res != nil {
				t.Fatalf("Load = %v, %v; want context.Canceled", res, err)
			}
			if dev.live != 0 || dev.flying != 0 {
				t.Errorf("%d buffers live and %d copies in flight after cancellation", dev.live, dev.flying)
			}
			if dev.writes >= len(data)/4096 || called != 0 {
				t.Errorf("load ran to %d copies and %d progress calls despite cancellation", dev.writes, called)
			}
			deadline := time.Now().Add(2 * time.Second)
			for runtime.NumGoroutine() > before && time.Now().Before(deadline) {
				time.Sleep(time.Millisecond)
			}
			if n := runtime.NumGoroutine(); n > before {
				t.Errorf("%d goroutines before the load, %d after", before, n)
			}
		})
	}
}

func TestVerify(t *testing.T) {
	data := pattern(7, 12<<20)
	f := writeTemp(t, "f", data)
	r := Range{Name: "w", File: f, Offset: 1000, Len: 11 << 20, Dst: 4096}
	for _, tt := range []struct {
		name     string
		verify   Verify
		flip     int64 // offset in the range of the corrupted byte, or -1
		caught   bool
		verified int64
	}{
		{"all clean", VerifyAll, -1, false, r.Len},
		{"all first byte", VerifyAll, 0, true, 0},
		{"all middle", VerifyAll, 5<<20 + 17, true, 0},
		{"all last byte", VerifyAll, r.Len - 1, true, 0},
		{"sample clean", VerifySample, -1, false, 4 * Window},
		{"sample first window", VerifySample, 99, true, 0},
		{"sample last window", VerifySample, r.Len - 1, true, 0},
		{"none", VerifyNone, 5 << 20, false, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dev := newFake(len(data))
			if tt.flip >= 0 {
				dev.flip = r.Dst + tt.flip
			}
			res, err := Load(context.Background(), dev, []Range{r}, Options{Backend: Direct, Verify: tt.verify, Windows: 4, Chunk: 1 << 20})
			if res == nil {
				t.Fatal(err)
			}
			rate, ok := res.Rate()
			var m *MismatchError
			if tt.caught {
				if !errors.As(err, &m) || m.Off != r.Offset+tt.flip || m.Want != data[m.Off] || m.Got != data[m.Off]^0x40 || m.Index != 0 {
					t.Fatalf("Load error = %v (%+v), want a mismatch at file offset %d", err, m, r.Offset+tt.flip)
				}
				want := fmt.Sprintf("verify range 0 (w): device offset %d holds %#02x where %s offset %d holds %#02x", r.Dst+tt.flip, m.Got, f, m.Off, m.Want)
				if !strings.Contains(err.Error(), want) {
					t.Errorf("error = %q, want %q", err, want)
				}
				if res.Verified || ok || res.Ranges[0].SHA256 != "" || !strings.Contains(res.String(), "FAILED") || !strings.Contains(res.String(), "rate withheld") {
					t.Errorf("a failed verification still reports: %v (rate %v %v)", res, rate, ok)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if res.VerifiedBytes != tt.verified || res.Ranges[0].VerifiedBytes != tt.verified {
				t.Errorf("verified %d bytes, want %d", res.VerifiedBytes, tt.verified)
			}
			switch tt.verify {
			case VerifyNone:
				if res.Verified || ok || !strings.Contains(res.String(), "unverified") || !strings.Contains(res.String(), "rate withheld") {
					t.Errorf("unverified load reports: %v (rate %v %v)", res, rate, ok)
				}
			case VerifySample:
				if !res.Verified || !ok || res.Ranges[0].SHA256 != "" || !strings.Contains(res.String(), "verified a sample of 4194304 of 11534336 bytes") {
					t.Errorf("sampled load reports: %v", res)
				}
			case VerifyAll:
				sum := sha256.Sum256(data[r.Offset : r.Offset+r.Len])
				if !res.Verified || !ok || res.Ranges[0].SHA256 != hex.EncodeToString(sum[:]) || !strings.Contains(res.String(), "verified all 11534336 bytes") {
					t.Errorf("verified load reports: %v", res)
				}
			}
		})
	}
}

func TestSpans(t *testing.T) {
	for _, n := range []int64{1, Window, 8 * Window, 8*Window + 1, 100*Window + 12345, 5 << 30} {
		r := Range{Offset: 777, Len: n}
		s := spans(3, r, Options{Verify: VerifySample, Windows: 8})
		if n <= 8*Window {
			if len(s) != 1 || !s[0].whole || s[0].off != r.Offset || s[0].n != n {
				t.Errorf("len %d: spans = %+v, want the whole range", n, s)
			}
			continue
		}
		if len(s) != 8 || s[0].off != r.Offset || s[7].off+s[7].n != r.Offset+n {
			t.Errorf("len %d: %d spans, first at %d, last ending at %d", n, len(s), s[0].off, s[7].off+s[7].n)
		}
		for i, sp := range s {
			if sp.n != Window || sp.whole || (i > 0 && sp.off < s[i-1].off+s[i-1].n) {
				t.Errorf("len %d: span %d = %+v overlaps or is not one window", n, i, sp)
			}
		}
	}
}

// fakeFiles is a fakeDevice that reads files into itself, with scripted
// transport counters.
type fakeFiles struct {
	*fakeDevice
	direct, compat uint64 // counters added per read
	t              Transport
	short          int64 // a read at or past this file offset returns 0
	opens, closes  int
}

func (d *fakeFiles) Transport() (Transport, error) { return d.t, nil }

func (d *fakeFiles) OpenFile(name string) (DeviceFile, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	d.opens++
	return &fakeDeviceFile{d, f}, nil
}

type fakeDeviceFile struct {
	d *fakeFiles
	f *os.File
}

func (f *fakeDeviceFile) Close() error { f.d.closes++; return f.f.Close() }

func (f *fakeDeviceFile) ReadToDevice(n, off, dst int64) (int64, error) {
	if f.d.short > 0 && off >= f.d.short {
		return 0, nil
	}
	n = min(n, 3000) // cuFile may return fewer bytes than asked
	if f.d.short > 0 {
		n = min(n, f.d.short-off)
	}
	m, err := f.f.ReadAt(f.d.mem[dst:dst+n], off)
	f.d.t.DirectReads += f.d.direct
	f.d.t.CompatReads += f.d.compat
	return int64(m), err
}

func TestCuFile(t *testing.T) {
	data := pattern(8, 50_000)
	f := writeTemp(t, "f", data)
	ranges := []Range{{Name: "a", File: f, Offset: 11, Len: 20_000, Dst: 100}, {Name: "b", File: f, Offset: 30_000, Len: 20_000, Dst: 30_000}}
	for _, tt := range []struct {
		name           string
		direct, compat uint64
		t              Transport
		mode, evidence string
	}{
		{"nvfs or p2pdma reads", 1, 0, Transport{Counted: true, DirectPossible: true, DirectReads: 40, CompatReads: 7}, "cufile gds", "moved by 14 nvidia-fs or P2PDMA and 0 POSIX"},
		{"posix reads", 0, 2, Transport{Counted: true, DirectReads: 3}, "cufile compat", "moved by 0 nvidia-fs or P2PDMA and 28 POSIX"},
		{"posix reads though a direct path exists", 0, 1, Transport{Counted: true, DirectPossible: true}, "cufile compat", "and 14 POSIX"},
		{"both", 1, 1, Transport{Counted: true, DirectPossible: true}, "cufile mixed", "moved by 14 nvidia-fs or P2PDMA and 14 POSIX"},
		{"no counters, no direct path", 1, 1, Transport{}, "cufile compat", "driver properties show no direct path"},
		{"no counters, direct path", 1, 1, Transport{DirectPossible: true}, "cufile unknown", "a direct path exists"},
		{"counters did not move, direct path", 0, 0, Transport{Counted: true, DirectPossible: true}, "cufile unknown", "no read counters moved"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tt.t.Detail = "DETAIL"
			dev := &fakeFiles{fakeDevice: newFake(len(data)), direct: tt.direct, compat: tt.compat, t: tt.t}
			var order []int
			res, err := Load(context.Background(), dev, ranges, Options{Backend: CuFile, Progress: func(i int, _ Range) { order = append(order, i) }})
			if err != nil {
				t.Fatal(err)
			}
			if res.Mode != tt.mode || !strings.Contains(res.ModeEvidence, tt.evidence) || !strings.HasSuffix(res.ModeEvidence, "DETAIL") {
				t.Errorf("mode = %q, evidence %q; want %q, %q", res.Mode, res.ModeEvidence, tt.mode, tt.evidence)
			}
			if !bytes.Equal(dev.mem[100:20_100], data[11:20_011]) || !bytes.Equal(dev.mem[30_000:], data[30_000:]) {
				t.Error("device contents differ from the ranges")
			}
			if !res.Verified || dev.opens != 1 || dev.closes != 1 || !slices.Equal(order, []int{0, 1}) {
				t.Errorf("verified %v, %d opens, %d closes, progress %v", res.Verified, dev.opens, dev.closes, order)
			}
		})
	}

	t.Run("unverified read reports no rate", func(t *testing.T) {
		dev := &fakeFiles{fakeDevice: newFake(len(data)), compat: 1, t: Transport{Counted: true}}
		res, err := Load(context.Background(), dev, ranges, Options{Backend: CuFile, Verify: VerifyNone})
		if err != nil {
			t.Fatal(err)
		}
		if _, ok := res.Rate(); ok || !strings.Contains(res.String(), "rate withheld, mode cufile compat, unverified") {
			t.Errorf("unverified cuFile load reports %v", res)
		}
	})
	t.Run("corrupt read is caught", func(t *testing.T) {
		dev := &fakeFiles{fakeDevice: newFake(len(data)), compat: 1, t: Transport{Counted: true}}
		dev.short = 0
		res, err := Load(context.Background(), corruptFiles{dev, 31_234}, ranges, Options{Backend: CuFile})
		var m *MismatchError
		if !errors.As(err, &m) || m.Index != 1 || m.Off != 31_234 || res == nil || res.Verified {
			t.Fatalf("Load = %v, %v; want a mismatch in range 1 at file offset 31234", res, err)
		}
	})
	t.Run("end of file", func(t *testing.T) {
		dev := &fakeFiles{fakeDevice: newFake(len(data)), short: 35_000}
		res, err := Load(context.Background(), dev, ranges, Options{Backend: CuFile})
		want := "range 1 (b): read " + f + " at offset 35000: got 0 of 15000 bytes"
		if err == nil || !strings.Contains(err.Error(), want) || res != nil || dev.closes != 1 {
			t.Fatalf("Load = %v, %v (%d closes); want an error containing %q", res, err, dev.closes, want)
		}
	})
	t.Run("cancelled", func(t *testing.T) {
		dev := &fakeFiles{fakeDevice: newFake(len(data))}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		res, err := Load(ctx, dev, ranges, Options{Backend: CuFile})
		if !errors.Is(err, context.Canceled) || res != nil || dev.closes != dev.opens || dev.t.CompatReads != 0 {
			t.Fatalf("Load = %v, %v; want context.Canceled before any read", res, err)
		}
	})
}

// corruptFiles flips one device byte after the read that covers it.
type corruptFiles struct {
	*fakeFiles
	at int64 // device offset
}

func (c corruptFiles) OpenFile(name string) (DeviceFile, error) {
	f, err := c.fakeFiles.OpenFile(name)
	return corruptFile{f, c}, err
}

type corruptFile struct {
	DeviceFile
	c corruptFiles
}

func (f corruptFile) ReadToDevice(n, off, dst int64) (int64, error) {
	m, err := f.DeviceFile.ReadToDevice(n, off, dst)
	if f.c.at >= dst && f.c.at < dst+m {
		f.c.mem[f.c.at] ^= 1
	}
	return m, err
}

// TestOpenDirect checks the real descriptor: on Linux, where the temporary
// directory's file system takes O_DIRECT, the Direct backend runs in
// o_direct mode; elsewhere it falls back and says so.
func TestOpenDirect(t *testing.T) {
	data := pattern(9, 1<<20+123)
	f := writeTemp(t, "f", data)
	dev := newFake(len(data))
	res, err := Load(context.Background(), dev, []Range{{File: f, Offset: 1, Len: int64(len(data)) - 1, Dst: 1}}, Options{Backend: Direct, Chunk: 64 << 10})
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(dev.mem[1:], data[1:]) {
		t.Fatal("device contents differ from the file")
	}
	t.Logf("%s; evidence %q", res, res.ModeEvidence)
	switch res.Mode {
	case "o_direct":
		if runtime.GOOS != "linux" || res.ModeEvidence != "" {
			t.Errorf("mode o_direct on %s with evidence %q", runtime.GOOS, res.ModeEvidence)
		}
	case "buffered, O_DIRECT unavailable":
		if !strings.Contains(res.ModeEvidence, "with O_DIRECT: ") {
			t.Errorf("fallback gives no reason: %q", res.ModeEvidence)
		}
	default:
		t.Errorf("mode = %q", res.Mode)
	}
}

// TestMmapChangedSize checks that the Mmap backend refuses a file whose
// size changed between the range check and the mapping.
func TestMmapChangedSize(t *testing.T) {
	f := writeTemp(t, "f", pattern(9, 10_000))
	opt := Options{Backend: Mmap}
	opt.open = func(name string, direct bool) (file, error) {
		f, err := openOS(name, false)
		return shortFile{file: f, size: 20_000}, err
	}
	_, err := Load(context.Background(), newFake(20_000), []Range{{File: f, Len: 10_000}}, opt)
	if want := "changed size from 20000 to 10000 bytes"; err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("Load error = %v, want one containing %q", err, want)
	}
}

// e4m3Inspect refuses a chunk holding a float8_e4m3fn NaN, naming its
// offset in the range.
func e4m3Inspect(r Range, off int64, b []byte) error {
	if i := cuda.IndexE4M3NaN(b); i >= 0 {
		return fmt.Errorf("e4m3 NaN %#02x at offset %d of %s", b[i], off+int64(i), r.Name)
	}
	return nil
}

// TestInspect checks that every byte of every range passes through Inspect
// once, at its offset, with each backend that stages; and that an Inspect
// error stops the load before the bad chunk is copied, naming the range
// and the offset.
func TestInspect(t *testing.T) {
	data := pattern(7, 200_000)
	for i, c := range data {
		if c&0x7f == 0x7f {
			data[i] = 0x7e
		}
	}
	f := writeTemp(t, "f", data)
	ranges := []Range{
		{Name: "head", File: f, Offset: 3, Len: 5000, Dst: 0},
		{Name: "body", File: f, Offset: 9000, Len: 150_001, Dst: 8192},
	}
	for _, backend := range []Backend{Buffered, Direct, Mmap} {
		t.Run(string(backend), func(t *testing.T) {
			var mu sync.Mutex
			seen := make([][]byte, len(ranges))
			for i, r := range ranges {
				seen[i] = make([]byte, r.Len)
			}
			calls := 0
			opt := Options{Backend: backend, Chunk: 8192, Inspect: func(r Range, off int64, b []byte) error {
				mu.Lock()
				defer mu.Unlock()
				calls++
				i := slices.IndexFunc(ranges, func(x Range) bool { return x == r })
				if i < 0 || off < 0 || off+int64(len(b)) > r.Len {
					return fmt.Errorf("chunk of %d bytes at %d of %+v", len(b), off, r)
				}
				if (r.Offset+off)%Align != 0 && off != 0 {
					return fmt.Errorf("chunk at %d of %s starts neither at the range nor at a multiple of Align", off, r.Name)
				}
				for k, c := range b {
					if seen[i][off+int64(k)] != 0 {
						return fmt.Errorf("byte %d of %s inspected twice", off+int64(k), r.Name)
					}
					seen[i][off+int64(k)] = c | 0x80 // never 0, so a repeat shows
				}
				return e4m3Inspect(r, off, b)
			}}
			dev := newFake(200_000)
			if _, err := Load(context.Background(), dev, ranges, opt); err != nil {
				t.Fatal(err)
			}
			for i, r := range ranges {
				for k, c := range seen[i] {
					if c != data[r.Offset+int64(k)]|0x80 {
						t.Fatalf("byte %d of %s: inspected %#02x, file has %#02x", k, r.Name, c&0x7f, data[r.Offset+int64(k)])
					}
				}
			}
			if calls < 20 {
				t.Errorf("%d calls; the ranges are about 20 chunks", calls)
			}
		})
	}

	// A NaN in the middle of a chunk of the second range.
	const at = 9000 + 3*8192 + 1234 // file offset
	for _, nan := range []byte{0x7f, 0xff} {
		bad := slices.Clone(data)
		bad[at] = nan
		g := writeTemp(t, "nan", bad)
		rs := slices.Clone(ranges)
		for i := range rs {
			rs[i].File = g
		}
		for _, backend := range []Backend{Buffered, Direct, Mmap} {
			t.Run(fmt.Sprintf("refuse %#02x %s", nan, backend), func(t *testing.T) {
				dev := newFake(200_000)
				res, err := Load(context.Background(), dev, rs, Options{Backend: backend, Chunk: 8192, Readers: 1, Buffers: 1, Inspect: e4m3Inspect})
				// The range's first chunk ends at the next multiple of Align;
				// whole chunks follow.
				first := int64(9000/Align+1) * Align
				chunk := first + (at-first)/8192*8192
				want := fmt.Sprintf("inspect range 1 (body) at offset %d: e4m3 NaN %#02x at offset %d of body", chunk-9000, nan, at-9000)
				if err == nil || res != nil || !strings.Contains(err.Error(), want) {
					t.Fatalf("Load = %v, %v; want an error containing %q", res, err, want)
				}
				if dst := rs[1].Dst + at - rs[1].Offset; dev.mem[dst] == nan {
					t.Errorf("the NaN byte reached the device")
				}
				if dev.live != 0 || dev.flying != 0 {
					t.Errorf("%d buffers live and %d copies in flight after a refused load", dev.live, dev.flying)
				}
			})
		}
	}
}

func BenchmarkInspectNaN(b *testing.B) {
	data := make([]byte, 64<<20)
	for i := range data {
		data[i] = byte(i % 0x7f)
	}
	f := filepath.Join(b.TempDir(), "f")
	if err := os.WriteFile(f, data, 0o644); err != nil {
		b.Fatal(err)
	}
	ranges := []Range{{File: f, Len: int64(len(data))}}
	for _, inspect := range []bool{false, true} {
		b.Run(fmt.Sprintf("inspect=%v", inspect), func(b *testing.B) {
			opt := Options{Backend: Mmap, Verify: VerifyNone}
			if inspect {
				opt.Inspect = e4m3Inspect
			}
			dev := hostDevice(make([]byte, len(data)))
			b.SetBytes(int64(len(data)))
			for b.Loop() {
				if _, err := Load(context.Background(), dev, ranges, opt); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// hostDevice is a Device in host memory whose copies finish at once.
type hostDevice []byte

type hostBuffer []byte

func (b hostBuffer) Bytes() []byte { return b }
func (b hostBuffer) Free() error   { return nil }

type hostDone struct{}

func (hostDone) Wait() error { return nil }

func (d hostDevice) Size() int64 { return int64(len(d)) }

func (d hostDevice) AllocBuffer(n int) (Buffer, error) {
	raw := make([]byte, n+Align)
	skip := (Align - int(uintptr(unsafe.Pointer(&raw[0]))%Align)) % Align
	return hostBuffer(raw[skip : skip+n]), nil
}

func (d hostDevice) Write(b Buffer, n int, off int64) (Pending, error) {
	copy(d[off:], b.Bytes()[:n])
	return hostDone{}, nil
}

func (d hostDevice) ReadAt(p []byte, off int64) (int, error) { return copy(p, d[off:]), nil }
