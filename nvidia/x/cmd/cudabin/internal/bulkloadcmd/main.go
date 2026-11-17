// Command bulkload measures the backends of package cudabulkload on this
// host: it writes a synthetic file, loads it into device memory with each
// backend, and prints for each the bytes, the seconds, the rate in GB/s if
// the load was verified, the mode the backend ran in and the verification.
//
// Usage:
//
//	bulkload [-size bytes] [-dir dir] [-backends list] [-verify all|sample|none]
//		[-ranges n] [-readers n] [-buffers n] [-chunk bytes] [-device n]
//
// The file is written to -dir, which decides the file system and storage
// device being measured, and is removed on exit. It is cut into -ranges
// ranges with unaligned ends, placed in the device in reverse order. The
// destination is zeroed before each backend, so a backend that copies
// nothing fails verification rather than passing on its predecessor's
// bytes.
//
// A rate through the page cache is not a storage rate. The command does
// not empty the cache, so around each backend it prints how much of the
// file the cache holds: a file just written is fully cached, and the
// buffered backend then measures memory copies. The direct backend in
// o_direct mode reads from the storage device whatever the cache holds.
// For cufile the mode line says whether the reads were GPUDirect Storage
// or cuFile's compatibility mode, and on what evidence.
//
// On a shared host run it under the host's GPU lock.
package bulkloadcmd

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/mmap"
)

type config struct {
	size     int64
	dir      string
	backends []mmap.Backend
	ranges   int
	opt      mmap.Options
}

// A target is the device memory a run loads into.
type target struct {
	dev   mmap.Device
	name  string
	zero  func() error // clears the destination
	close func() error
}

func Run(args []string) int {
	log.SetFlags(0)
	log.SetPrefix("bulkload: ")
	var cfg config
	fs := flag.NewFlagSet("bulkload", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	fs.Int64Var(&cfg.size, "size", 64<<20, "size of the synthetic file in `bytes`")
	fs.StringVar(&cfg.dir, "dir", ".", "`directory` to write the synthetic file in")
	backends := fs.String("backends", "buffered,direct,cufile", "comma-separated `list` of backends")
	verify := fs.String("verify", "all", "verification: all, sample or none")
	fs.IntVar(&cfg.ranges, "ranges", 8, "number of ranges to cut the file into")
	fs.IntVar(&cfg.opt.Readers, "readers", 0, "reading goroutines of the direct backend (default 4)")
	fs.IntVar(&cfg.opt.Buffers, "buffers", 0, "staging buffers of the direct backend (default twice -readers)")
	fs.IntVar(&cfg.opt.Chunk, "chunk", 0, "staging buffer size in `bytes` (default 16 MiB)")
	device := fs.Int("device", 0, "CUDA device ordinal")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	for _, b := range strings.Split(*backends, ",") {
		cfg.backends = append(cfg.backends, mmap.Backend(b))
	}
	cfg.opt.Verify = mmap.Verify(*verify)
	err := run(os.Stdout, cfg, func(size int64) (*target, error) { return openDevice(*device, size) })
	if err != nil {
		log.Print(err)
		return 1
	}
	return 0
}

func openDevice(ordinal int, size int64) (*target, error) {
	dev, err := cuda.NewDevice(ordinal)
	if err != nil {
		return nil, err
	}
	name, err := dev.Name()
	if err != nil {
		return nil, errors.Join(err, dev.Close())
	}
	stream, err := dev.NewStream()
	if err != nil {
		return nil, errors.Join(err, dev.Close())
	}
	dst, err := cuda.Alloc[byte](dev, int(size))
	if err != nil {
		return nil, errors.Join(err, dst.Close(), stream.Close(), dev.Close())
	}
	mem, err := mmap.NewMemory(dst, stream)
	if err != nil {
		return nil, errors.Join(err, dst.Close(), stream.Close(), dev.Close())
	}
	return &target{
		dev:  mem,
		name: name,
		zero: func() error {
			if err := dst.MemsetAsync(0, stream); err != nil {
				return err
			}
			return stream.Synchronize(nil)
		},
		close: func() error { return errors.Join(mem.Close(), dst.Close(), stream.Close(), dev.Close()) },
	}, nil
}

// run writes the synthetic file, loads it with each backend and prints
// the results to w. It returns an error if any backend failed.
func run(w io.Writer, cfg config, open func(size int64) (*target, error)) (err error) {
	if cfg.ranges < 1 || cfg.size < int64(cfg.ranges)*8 {
		return fmt.Errorf("cannot cut %d bytes into %d ranges", cfg.size, cfg.ranges)
	}
	path, err := synthesize(cfg.dir, cfg.size)
	if path != "" {
		defer func() { err = errors.Join(err, os.Remove(path)) }()
	}
	if err != nil {
		return err
	}
	ranges := cut(path, cfg.size, cfg.ranges)
	var total int64
	for _, r := range ranges {
		total += r.Len
	}
	t, err := open(cfg.size)
	if err != nil {
		return fmt.Errorf("open device: %w", err)
	}
	defer func() { err = errors.Join(err, t.close()) }()
	fmt.Fprintf(w, "device: %s\nfile: %d bytes, written and synced just now; %d ranges, %d bytes, unaligned ends, reverse placement\n", t.name, cfg.size, len(ranges), total)

	var failed []string
	for _, b := range cfg.backends {
		if err := t.zero(); err != nil {
			return fmt.Errorf("zero the destination: %w", err)
		}
		before := resident(path)
		opt := cfg.opt
		opt.Backend = b
		res, err := mmap.Load(context.Background(), t.dev, ranges, opt)
		if res == nil {
			fmt.Fprintf(w, "\n%s: FAILED: %v\n", b, err)
			failed = append(failed, string(b))
			continue
		}
		fmt.Fprintf(w, "\n%s\n", res)
		if res.ModeEvidence != "" {
			fmt.Fprintf(w, "  mode evidence: %s\n", res.ModeEvidence)
		}
		fmt.Fprintf(w, "  page cache: %s before the load, %s after the load and its verification%s\n", before, resident(path), cacheNote(res, before))
		if err != nil {
			fmt.Fprintf(w, "  %v\n", err)
			failed = append(failed, string(b))
		}
	}
	if len(failed) > 0 {
		return fmt.Errorf("failed: %s", strings.Join(failed, ", "))
	}
	return nil
}

// cacheNote says what the page cache state means for the result's rate.
func cacheNote(res *mmap.Result, before residency) string {
	if _, ok := res.Rate(); !ok {
		return ""
	}
	switch {
	case res.Mode == "o_direct":
		return "; O_DIRECT reads bypass the cache, so the rate includes the storage device"
	case res.Backend == mmap.CuFile:
		return "; this command does not know whether cuFile's reads used the cache"
	case !before.known:
		return "; the rate is a storage rate only if the file was not cached"
	case before.pages == 0:
		return "; cold cache, so the rate includes the storage device"
	}
	return "; warm cache, so the rate is NOT a storage rate"
}

// A residency is how much of a file the page cache holds.
type residency struct {
	known        bool
	pages, total int
}

func (r residency) String() string {
	if !r.known {
		return "unknown"
	}
	return fmt.Sprintf("%.1f%% of the file resident", 100*float64(r.pages)/float64(max(r.total, 1)))
}

// synthesize writes size pseudo-random bytes to a new file in dir and
// syncs it. It returns the path even on error, if the file was created.
func synthesize(dir string, size int64) (string, error) {
	f, err := os.CreateTemp(dir, "bulkload-*.bin")
	if err != nil {
		return "", err
	}
	path := f.Name()
	rng := rand.NewChaCha8([32]byte{0: 0xb1, 1: 0x0c})
	buf := make([]byte, 4<<20)
	for left := size; left > 0; {
		p := buf[:min(left, int64(len(buf)))]
		rng.Read(p)
		if _, err := f.Write(p); err != nil {
			return path, errors.Join(err, f.Close())
		}
		left -= int64(len(p))
	}
	if err := f.Sync(); err != nil {
		return path, errors.Join(err, f.Close())
	}
	return path, f.Close()
}

// cut divides the first size bytes of path into n ranges whose ends are
// not multiples of the block size, leaving small gaps, and places them in
// the device in reverse order with the same gaps.
func cut(path string, size int64, n int) []mmap.Range {
	ranges := make([]mmap.Range, n)
	for i := range n {
		lo, hi := size*int64(i)/int64(n)+int64(i%3)+1, size*int64(i+1)/int64(n)-int64(i%2)-1
		ranges[i] = mmap.Range{Name: fmt.Sprintf("range%d", i), File: path, Offset: lo, Len: hi - lo, Dst: size - hi}
	}
	return ranges
}
