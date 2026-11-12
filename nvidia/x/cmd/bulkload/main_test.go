package main

import (
	"bytes"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudabulkload"
)

// hostTarget is device memory in a byte slice. Its copies can be turned
// off, as a backend that reports success and delivers nothing.
type hostTarget struct {
	mem  []byte
	drop bool
}

type hostBuffer []byte

func (b hostBuffer) Bytes() []byte { return b }
func (b hostBuffer) Free() error   { return nil }

type done struct{}

func (done) Wait() error { return nil }

func (d *hostTarget) Size() int64 { return int64(len(d.mem)) }

func (d *hostTarget) AllocBuffer(n int) (cudabulkload.Buffer, error) {
	return hostBuffer(make([]byte, n)), nil
}

func (d *hostTarget) Write(b cudabulkload.Buffer, n int, off int64) (cudabulkload.Pending, error) {
	if !d.drop {
		copy(d.mem[off:], b.Bytes()[:n])
	}
	return done{}, nil
}

func (d *hostTarget) ReadAt(p []byte, off int64) (int, error) { return copy(p, d.mem[off:]), nil }

func (d *hostTarget) open(size int64) (*target, error) {
	d.mem = make([]byte, size)
	return &target{dev: d, name: "host memory", zero: func() error { clear(d.mem); return nil }, close: func() error { return nil }}, nil
}

func TestRun(t *testing.T) {
	dir := t.TempDir()
	cfg := config{size: 3<<20 + 77, dir: dir, ranges: 5, backends: []cudabulkload.Backend{"buffered", "direct", "cufile"}}
	cfg.opt.Chunk = 64 << 10
	var out bytes.Buffer
	var dev hostTarget
	err := run(&out, cfg, dev.open)
	// A host target is not a FileDevice, so cufile fails and the others run.
	if err == nil || err.Error() != "failed: cufile" {
		t.Fatalf("run error = %v, want failed: cufile\n%s", err, &out)
	}
	for _, want := range []string{
		`(?m)^device: host memory$`,
		`(?m)^file: 3145805 bytes, written and synced just now; 5 ranges, 3145789 bytes, unaligned ends, reverse placement$`,
		`(?m)^buffered: 3145789 bytes in \d+\.\d+s, \d+\.\d+ GB/s, mode buffered, verified all 3145789 bytes against device readback in `,
		`(?m)^direct: 3145789 bytes in \d+\.\d+s, \d+\.\d+ GB/s, mode (o_direct|buffered, O_DIRECT unavailable), verified all 3145789 bytes`,
		`(?m)^cufile: FAILED: .*cannot read files into its memory`,
		`(?m)^  page cache: .* before the load, .* after the load and its verification; `,
	} {
		if !regexp.MustCompile(want).Match(out.Bytes()) {
			t.Errorf("output lacks %s:\n%s", want, &out)
		}
	}
	if left, _ := filepath.Glob(filepath.Join(dir, "*")); len(left) != 0 {
		t.Errorf("synthetic file left behind: %v", left)
	}

	// The destination is zeroed between backends: a backend that copies
	// nothing must fail verification, not pass on the bytes of the one
	// before it.
	out.Reset()
	cfg.backends = []cudabulkload.Backend{"buffered", "direct"}
	zeroed := 0
	err = run(&out, cfg, func(size int64) (*target, error) {
		tg, err := dev.open(size)
		zero := tg.zero
		tg.zero = func() error {
			zeroed++
			dev.drop = zeroed == 2
			return zero()
		}
		return tg, err
	})
	dev.drop = false
	if err == nil || err.Error() != "failed: direct" || !strings.Contains(out.String(), "rate withheld") || !strings.Contains(out.String(), "verification (all) FAILED") {
		t.Errorf("run with a second backend that copies nothing: %v\n%s", err, &out)
	}

	// Unverified, a load reports no rate.
	out.Reset()
	cfg.opt.Verify = cudabulkload.VerifyNone
	if err := run(&out, cfg, dev.open); err != nil || strings.Contains(out.String(), "GB/s") || strings.Count(out.String(), "rate withheld") != 2 || strings.Count(out.String(), "unverified") != 2 {
		t.Errorf("unverified run: %v\n%s", err, &out)
	}
}

func TestCut(t *testing.T) {
	for _, tt := range []struct {
		size int64
		n    int
	}{{64 << 20, 8}, {4 << 30, 8}, {4096, 1}, {100, 7}, {1 << 20, 64}} {
		ranges := cut("f", tt.size, tt.n)
		var unaligned int
		for i, r := range ranges {
			if r.Len <= 0 || r.Offset < 0 || r.Offset+r.Len > tt.size || r.Dst < 0 || r.Dst+r.Len > tt.size {
				t.Errorf("cut(%d, %d)[%d] = %+v is outside the file or device", tt.size, tt.n, i, r)
			}
			if i > 0 && (ranges[i-1].Offset+ranges[i-1].Len > r.Offset || r.Dst+r.Len > ranges[i-1].Dst) {
				t.Errorf("cut(%d, %d)[%d] overlaps its predecessor or is not placed before it", tt.size, tt.n, i)
			}
			if r.Offset%4096 != 0 && (r.Offset+r.Len)%4096 != 0 {
				unaligned++
			}
		}
		if unaligned != tt.n {
			t.Errorf("cut(%d, %d): %d of %d ranges have unaligned ends", tt.size, tt.n, unaligned, tt.n)
		}
	}
}

func TestSynthesize(t *testing.T) {
	path, err := synthesize(t.TempDir(), 5<<20+3)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil || len(data) != 5<<20+3 {
		t.Fatalf("read %d bytes: %v", len(data), err)
	}
	// The content must not repeat with the write block, or a misplaced
	// block would verify.
	if bytes.Equal(data[:1<<20], data[4<<20:5<<20]) || bytes.Count(data, []byte{0}) > len(data)/100 {
		t.Error("synthetic content repeats or is mostly zero")
	}
}
