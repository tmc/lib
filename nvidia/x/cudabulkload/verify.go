package cudabulkload

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sync"
)

// A Result describes one load.
type Result struct {
	// Backend is the backend that ran.
	Backend Backend `json:"backend"`
	// Mode says how the backend moved the bytes: "buffered", "o_direct",
	// "buffered, O_DIRECT unavailable", "mixed o_direct and buffered",
	// "cufile gds", "cufile compat", "cufile mixed" or "cufile unknown".
	Mode string `json:"mode"`
	// ModeEvidence says what Mode rests on when it is not the plain case,
	// such as the cuFile read counters or the error from an O_DIRECT open.
	ModeEvidence string `json:"mode_evidence,omitempty"`
	// Bytes is the total length of the ranges.
	Bytes int64 `json:"bytes"`
	// Seconds is the time from the first open to the end of the last copy.
	// It includes allocating staging buffers and, on a Memory's first
	// CuFile load, opening the cuFile driver; it excludes verification.
	Seconds float64 `json:"seconds"`
	// Verify is the verification that was asked for.
	Verify Verify `json:"verify"`
	// Verified reports that verification ran and found no difference.
	Verified bool `json:"verified"`
	// VerifiedBytes is the number of bytes compared with the device.
	VerifiedBytes int64 `json:"verified_bytes"`
	// VerifySeconds is the time verification took.
	VerifySeconds float64 `json:"verify_seconds"`
	// Ranges has one entry per range, in the order given to Load.
	Ranges []RangeResult `json:"ranges"`
}

// A RangeResult is the outcome of one range.
type RangeResult struct {
	Range
	// VerifiedBytes is the number of the range's bytes compared with the
	// device.
	VerifiedBytes int64 `json:"verified_bytes"`
	// SHA256 is the hex SHA-256 of the range as read from the file during
	// verification. It is set only when the whole range was compared and
	// found equal, so it is also the digest of the device contents.
	SHA256 string `json:"sha256,omitempty"`
}

// Rate returns the load rate in bytes per second. It reports false, and no
// rate, unless the load was verified: a count of bytes submitted is not a
// count of bytes delivered. After VerifySample the rate is that of a load
// whose sampled windows arrived; [Result.String] says so.
func (r *Result) Rate() (float64, bool) {
	if !r.Verified || r.Seconds <= 0 {
		return 0, false
	}
	return float64(r.Bytes) / r.Seconds, true
}

// String returns a one-line summary: backend, bytes, seconds, the rate if
// there is one, the mode and the verification.
func (r *Result) String() string {
	rate := "rate withheld"
	if v, ok := r.Rate(); ok {
		rate = fmt.Sprintf("%.3f GB/s", v/1e9)
	}
	var v string
	switch {
	case r.Verify == VerifyNone:
		v = "unverified"
	case !r.Verified:
		v = fmt.Sprintf("verification (%s) FAILED", r.Verify)
	case r.Verify == VerifyAll:
		v = fmt.Sprintf("verified all %d bytes against device readback in %.3fs", r.VerifiedBytes, r.VerifySeconds)
	default:
		v = fmt.Sprintf("verified a sample of %d of %d bytes against device readback in %.3fs", r.VerifiedBytes, r.Bytes, r.VerifySeconds)
	}
	return fmt.Sprintf("%s: %d bytes in %.3fs, %s, mode %s, %s", r.Backend, r.Bytes, r.Seconds, rate, r.Mode, v)
}

// A MismatchError reports that device memory does not hold the file's bytes.
type MismatchError struct {
	Index int    // index of the range
	Range Range  // the range
	Off   int64  // offset in Range.File of the first differing byte
	Want  byte   // the file's byte
	Got   byte   // the device's byte
	Mode  Verify // the verification that found it
}

func (e *MismatchError) Error() string {
	return fmt.Sprintf("verify %s: device offset %d holds %#02x where %s offset %d holds %#02x",
		label(e.Index, e.Range), e.Range.Dst+e.Off-e.Range.Offset, e.Got, e.Range.File, e.Off, e.Want)
}

// verifyChunk is the size of one comparison.
const verifyChunk = 4 << 20

// A span is part of a range to verify.
type span struct {
	ri     int
	off, n int64 // offset in the file
	whole  bool
}

// verify compares the device with the files. The file side is a fresh read
// through the page cache and the device side is a readback, so neither
// passes through the staging buffers or the cuFile transfer under test.
func verify(ctx context.Context, dev Device, src *sources, opt Options, res *Result) error {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	work := make(chan span)
	go func() {
		defer close(work)
		for i, rr := range res.Ranges {
			for _, s := range spans(i, rr.Range, opt) {
				select {
				case work <- s:
				case <-ctx.Done():
					return
				}
			}
		}
	}()
	var mu sync.Mutex
	var wg sync.WaitGroup
	for range opt.Readers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			want := make([]byte, verifyChunk)
			got := make([]byte, verifyChunk)
			for s := range work {
				sum, err := compare(ctx, dev, src, res.Ranges[s.ri].Range, s, opt.Verify, want, got)
				if err != nil {
					cancel(err)
					return
				}
				mu.Lock()
				rr := &res.Ranges[s.ri]
				rr.VerifiedBytes += s.n
				res.VerifiedBytes += s.n
				if s.whole {
					rr.SHA256 = sum
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	for range work {
	}
	return context.Cause(ctx)
}

func compare(ctx context.Context, dev Device, src *sources, r Range, s span, mode Verify, want, got []byte) (string, error) {
	f := src.files[r.File]
	h := sha256.New()
	for off, end := s.off, s.off+s.n; off < end; {
		if err := context.Cause(ctx); err != nil {
			return "", err
		}
		n := min(int64(len(want)), end-off)
		w, g := want[:n], got[:n]
		if err := f.read(w, off, false); err != nil {
			return "", err
		}
		dst := r.Dst + off - r.Offset
		if m, err := dev.ReadAt(g, dst); err != nil || m != len(g) {
			return "", fmt.Errorf("read back %d bytes at device offset %d: got %d: %w", len(g), dst, m, err)
		}
		if !bytes.Equal(w, g) {
			i := 0
			for w[i] == g[i] {
				i++
			}
			return "", &MismatchError{Index: s.ri, Range: r, Off: off + int64(i), Want: w[i], Got: g[i], Mode: mode}
		}
		h.Write(w)
		off += n
	}
	if !s.whole {
		return "", nil
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// spans returns the parts of r to verify.
func spans(ri int, r Range, opt Options) []span {
	if r.Len == 0 {
		return nil
	}
	if opt.Verify == VerifyAll || r.Len <= int64(opt.Windows)*Window {
		return []span{{ri: ri, off: r.Offset, n: r.Len, whole: true}}
	}
	// The first window, the last, and the rest in windows-2 equal strata
	// between them, each at an offset drawn from the range's index.
	out := []span{{ri: ri, off: r.Offset, n: Window}}
	mid := r.Len - 2*Window
	k := int64(opt.Windows - 2)
	seed := uint64(ri)*0x9e3779b97f4a7c15 + uint64(r.Len)
	for i := range k {
		lo, hi := Window+mid*i/k, Window+mid*(i+1)/k
		seed ^= seed >> 30
		seed *= 0xbf58476d1ce4e5b9
		seed ^= seed >> 27
		off := lo
		if room := hi - lo - Window; room > 0 {
			off += int64(seed % uint64(room+1))
		}
		out = append(out, span{ri: ri, off: r.Offset + off, n: min(Window, hi-lo)})
	}
	return append(out, span{ri: ri, off: r.Offset + r.Len - Window, n: Window})
}
