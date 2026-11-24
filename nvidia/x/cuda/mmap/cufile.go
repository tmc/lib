package mmap

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// A FileDevice is a Device that can read a file into its own memory with no
// host staging copy by the caller, as cuFile does. The CuFile backend needs
// one. [Memory] is a FileDevice on Linux.
type FileDevice interface {
	Device
	// OpenFile prepares the named file for reads into the device.
	OpenFile(name string) (DeviceFile, error)
	// Transport reports how the reads so far were carried.
	Transport() (Transport, error)
}

// A DeviceFile is a file opened by a [FileDevice].
type DeviceFile interface {
	// ReadToDevice reads up to n bytes at offset off of the file to offset
	// dst of the device and returns the number read. A return of 0 with a
	// nil error means end of file.
	ReadToDevice(n, off, dst int64) (int64, error)
	Close() error
}

// A Transport says how a FileDevice's reads were carried. cuFile serves a
// read either on a direct path between storage and device memory (GPUDirect
// Storage, through the nvidia-fs driver or PCI P2PDMA) or, in its
// compatibility mode, with POSIX reads into host memory that it then copies
// to the device. cuFile does not say which per call. It counts reads of
// each kind in its level-3 per-GPU statistics, and its driver properties
// say whether a direct path exists at all.
type Transport struct {
	// Counted reports that DirectReads and CompatReads are counters read
	// from the library.
	Counted bool
	// DirectReads counts reads carried by nvidia-fs or P2PDMA.
	DirectReads uint64
	// CompatReads counts reads carried by POSIX I/O.
	CompatReads uint64
	// DirectPossible reports whether the driver properties show a direct
	// path: a loaded nvidia-fs driver or a P2P flag on some file system.
	DirectPossible bool
	// Detail describes the library, driver and properties in words.
	Detail string
}

// cuFileChunk is the largest single cuFile read. It bounds the time between
// checks for cancellation; cuFile splits and parallelizes a read itself.
const cuFileChunk = 1 << 30

func loadCuFile(ctx context.Context, dev Device, ranges []Range, opt Options) (mode, evidence string, err error) {
	fd, ok := dev.(FileDevice)
	if !ok {
		return "", "", fmt.Errorf("device %T cannot read files into its memory: %w", dev, errors.ErrUnsupported)
	}
	before, err := fd.Transport()
	if err != nil {
		return "", "", fmt.Errorf("read transport counters: %w", err)
	}
	if opt.StrictDirect && !before.DirectPossible {
		return "", "", fmt.Errorf("strict direct mode refused cufile with no direct path (%s): %w", before.Detail, cuda.ErrUnsupported)
	}
	files := make(map[string]DeviceFile)
	defer func() {
		for name, f := range files {
			if cerr := f.Close(); cerr != nil && err == nil {
				err = fmt.Errorf("close %s: %w", name, cerr)
			}
		}
	}()
	if bfd, ok := fd.(BatchFileDevice); ok && opt.BatchSize > 0 {
		if err := loadCuFileBatch(ctx, bfd, ranges, opt, files); err != nil {
			return "", "", err
		}
	} else {
		for i, r := range ranges {
			f := files[r.File]
			if f == nil && r.Len > 0 {
				f, err = fd.OpenFile(r.File)
				if err != nil {
					return "", "", fmt.Errorf("%s: open %s: %w", label(i, r), r.File, err)
				}
				files[r.File] = f
			}
			for done := int64(0); done < r.Len; {
				if err := ctx.Err(); err != nil {
					return "", "", err
				}
				want := min(r.Len-done, cuFileChunk)
				n, err := f.ReadToDevice(want, r.Offset+done, r.Dst+done)
				if err != nil {
					return "", "", fmt.Errorf("%s: read %s at offset %d: %w", label(i, r), r.File, r.Offset+done, err)
				}
				if n <= 0 || n > want {
					return "", "", fmt.Errorf("%s: read %s at offset %d: got %d of %d bytes", label(i, r), r.File, r.Offset+done, n, want)
				}
				done += n
			}
			if opt.Progress != nil {
				opt.Progress(i, r)
			}
		}
	}
	after, err := fd.Transport()
	if err != nil {
		return "", "", fmt.Errorf("read transport counters: %w", err)
	}
	mode, evidence = classify(before, after)
	if opt.StrictDirect && mode != "gds" {
		return "", "", fmt.Errorf("strict direct mode refused cufile %s (%s): %w", mode, evidence, cuda.ErrUnsupported)
	}
	return "cufile " + mode, evidence, nil
}

// classify names the transport of the reads between two samples: "gds",
// "compat", "mixed" or "unknown". The counters decide when they moved.
// When they are absent or did not move, a library with no direct path can
// only have run in compatibility mode; otherwise the transport is unknown.
func classify(before, after Transport) (mode, evidence string) {
	if before.Counted && after.Counted {
		d, c := after.DirectReads-before.DirectReads, after.CompatReads-before.CompatReads
		evidence = fmt.Sprintf("per-GPU read counters moved by %d nvidia-fs or P2PDMA and %d POSIX; %s", d, c, after.Detail)
		switch {
		case d > 0 && c > 0:
			return "mixed", evidence
		case d > 0:
			return "gds", evidence
		case c > 0:
			return "compat", evidence
		}
	}
	if !after.DirectPossible {
		return "compat", "no read counters moved; driver properties show no direct path; " + after.Detail
	}
	return "unknown", "no read counters moved and a direct path exists; " + after.Detail
}
