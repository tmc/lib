//go:build linux

package main

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/tmc/lib/examples/ds4-min/dsv41"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

//go:embed cuda_v41_aligned_q8.cu
var cudaV41AlignedQ8Source string

const cudaV41AlignedQ8Route = "aligned-q8_0/canonical-q8_1/single-column"

func cudaV41AlignedQ8Eligible(d dsv41.TensorDescriptor) bool {
	if d.Encoding != 8 || d.Offset < 0 || d.Bytes < 0 || d.Offset > math.MaxInt64-d.Bytes || len(d.Dimensions) != 2 || d.Dimensions[0]%1024 != 0 || d.Dimensions[1]%128 != 0 {
		return false
	}
	k, m, ok := cudaV41AlignedQ8NamedShape(d.Name)
	if !ok {
		return false
	}
	return d.Dimensions[0] == k && d.Dimensions[1] == m && d.Bytes == int64(k/32*34*m) && d.Bytes >= 2*1024*1024
}

// cudaV41AlignedMatrix owns one immutable transformed matrix and its module.
// The caller owns the foundation through Close. Raw source is needed through
// constructor drain only; an enclosing model may keep a longer source contract.
// A matrix is shared by requests, but never contains request scratch.
type cudaV41AlignedMatrix struct {
	mu                                    sync.Mutex
	r                                     *cudaFoundation
	model                                 *dsv41.Model
	descriptor                            dsv41.TensorDescriptor
	module                                driver.Module
	clear, repack, quantize, matvec, dots driver.Function
	aligned                               cudamem.Slice[byte]
	scaleBytes                            uint64
	warps                                 uint32
	raw                                   cudamem.Slice[byte]
	users                                 int
	ready, closing                        bool
}

// cudaV41AlignedQ8 owns one request's canonical activation scratch and a borrow
// of a matrix. Failure invalidates this evaluator, not another matrix user.
type cudaV41AlignedQ8 struct {
	mu                                    sync.Mutex
	r                                     *cudaFoundation
	descriptor                            dsv41.TensorDescriptor
	module                                driver.Module
	clear, repack, quantize, matvec, dots driver.Function
	aligned, activation                   cudamem.Slice[byte]
	scaleBytes                            uint64
	warps                                 uint32
	valid, closing, ready                 bool
	pendingRaw                            cudamem.Slice[byte]
	pending                               []cudamem.Slice[float32]
	matrix                                *cudaV41AlignedMatrix
	ownedMatrix                           *cudaV41AlignedMatrix // only legacy standalone constructors
}

func newCUDAV41AlignedQ8(r *cudaFoundation, w cudaV41Layer0Q8Weight) (*cudaV41AlignedQ8, error) {
	return compileCUDAV41AlignedQ8(r, w, cudaV41AlignedQ8Source)
}

func compileCUDAV41AlignedQ8(r *cudaFoundation, w cudaV41Layer0Q8Weight, source string) (*cudaV41AlignedQ8, error) {
	m, err := compileCUDAV41AlignedMatrix(r, w, source)
	if err != nil {
		if m != nil {
			return &cudaV41AlignedQ8{r: r, ownedMatrix: m}, err
		}
		return nil, err
	}
	s, err := m.NewEvaluator()
	if s == nil {
		s = &cudaV41AlignedQ8{r: r}
	}
	s.ownedMatrix = m
	if err != nil {
		if e := s.Close(); e != nil {
			return s, errors.Join(err, e)
		}
		return nil, err
	}
	return s, nil
}

func newCUDAV41AlignedMatrix(r *cudaFoundation, w cudaV41Layer0Q8Weight) (*cudaV41AlignedMatrix, error) {
	return compileCUDAV41AlignedMatrix(r, w, cudaV41AlignedQ8Source)
}

func compileCUDAV41AlignedMatrix(r *cudaFoundation, w cudaV41Layer0Q8Weight, source string) (*cudaV41AlignedMatrix, error) {
	if r == nil || r.device == nil || !cudaV41AlignedQ8Eligible(w.Descriptor) || w.Data.Len() != int(w.Descriptor.Bytes) || w.Data.Ptr() == 0 || uint64(w.Data.Ptr()) > math.MaxUint64-uint64(w.Data.Len()) {
		return nil, errors.New("V4.1 aligned Q8: unsupported descriptor or source")
	}
	if err := cudaV41AlignedDeviceRange(r, w.Data.Ptr(), uint64(w.Data.Len())); err != nil {
		return nil, err
	}
	d := w.Descriptor
	d.Dimensions = append([]uint64(nil), d.Dimensions...)
	s := &cudaV41AlignedMatrix{r: r, descriptor: d, warps: 1, raw: w.Data}
	major, minor, err := r.device.ComputeCapability()
	if err != nil {
		return nil, err
	}
	if major == 12 && minor == 1 {
		s.warps = 16
	}
	p, err := compileCUDAV41Device(source, nvrtcx.WithName("cuda_v41_aligned_q8.cu"), nvrtcx.WithDeviceArch(r.device), nvrtcx.WithFlag("--use_fast_math"))
	if err != nil {
		return nil, err
	}
	s.module, _, err = p.LoadOutputWithLog(r.device, nvrtcx.OutputCUBIN)
	if err == nil {
		err = r.device.WithContext(func() error {
			for _, v := range []struct {
				name string
				fn   *driver.Function
			}{{"ds4_v41_aligned_clear", &s.clear}, {"ds4_v41_aligned_repack", &s.repack}, {"ds4_v41_aligned_quantize", &s.quantize}, {"ds4_v41_aligned_matvec", &s.matvec}, {"ds4_v41_aligned_dots", &s.dots}} {
				f, e := s.module.Function(v.name)
				if e != nil {
					return e
				}
				*v.fn = f
			}
			return nil
		})
	}
	nblk := d.Dimensions[0] / 32 * d.Dimensions[1]
	s.scaleBytes = (nblk*2 + 63) &^ uint64(63)
	nbytes := s.scaleBytes + nblk*32
	if nbytes > uint64(math.MaxInt) {
		err = errors.Join(err, errors.New("V4.1 aligned Q8: artifact overflow"))
	}
	if err == nil {
		s.aligned, err = cudamem.Alloc[byte](r.device, int(nbytes))
	}
	if err == nil {
		err = r.device.WithContext(func() error {
			if e := cudalaunch.Kernel(s.clear).Grid(uint32((nbytes+255)/256), 1, 1).Block(256, 1, 1).On(r.stream()).Launch(s.aligned, nbytes); e != nil {
				return e
			}
			return cudalaunch.Kernel(s.repack).Grid(uint32((nblk*34+255)/256), 1, 1).Block(256, 1, 1).On(r.stream()).Launch(s.aligned, w.Data, nblk, s.scaleBytes)
		})
	}
	if err == nil {
		err = r.device.WithContext(func() error { return syncStream(r.stream()) })
	}
	if err != nil {
		if e := s.Close(); e != nil {
			return s, errors.Join(err, e)
		}
		return nil, err
	}
	s.ready = true
	return s, nil
}

// cudaV41AlignedDeviceRange qualifies actual allocation context and extent,
// rather than accepting a same-shaped pointer from another foundation.
func cudaV41AlignedDeviceRange(r *cudaFoundation, p driver.DevicePtr, n uint64) error {
	return r.device.WithContext(func() error {
		current, err := driver.CtxGetCurrent()
		if err != nil {
			return err
		}
		var owner driver.Context
		if err := p.PointerGetAttribute(unsafe.Pointer(&owner), driver.PointerAttributeContext); err != nil {
			return err
		}
		if owner != current {
			return errors.New("V4.1 aligned Q8: foreign device context")
		}
		base, bytes, err := p.MemGetAddressRange()
		if err != nil {
			return err
		}
		if p < base || uint64(p-base) > uint64(bytes) || n > uint64(bytes)-uint64(p-base) {
			return errors.New("V4.1 aligned Q8: allocation range exceeded")
		}
		return nil
	})
}

// NewEvaluator borrows the matrix until the evaluator closes successfully.
// A nonnil evaluator returned with an error still owns cleanup obligations.
func (m *cudaV41AlignedMatrix) NewEvaluator() (*cudaV41AlignedQ8, error) {
	if m == nil {
		return nil, errors.New("V4.1 aligned matrix: closed")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.ready || m.closing || m.module == 0 {
		return nil, errors.New("V4.1 aligned matrix: unavailable")
	}
	d := m.descriptor
	d.Dimensions = append([]uint64(nil), d.Dimensions...)
	s := &cudaV41AlignedQ8{r: m.r, descriptor: d, module: m.module, clear: m.clear, repack: m.repack, quantize: m.quantize, matvec: m.matvec, dots: m.dots, aligned: m.aligned, scaleBytes: m.scaleBytes, warps: m.warps, matrix: m}
	m.users++
	var err error
	s.activation, err = cudamem.Alloc[byte](m.r.device, int(d.Dimensions[0]/32*36))
	if err != nil {
		if s.activation.Ptr() != 0 {
			return s, err
		}
		m.users--
		s.matrix = nil
		return nil, err
	}
	s.ready = true
	s.valid = true
	return s, nil
}

// Close refuses outstanding evaluators without changing admission. After the
// last borrow closes, a failed drain/free/unload is retryable on this owner.
func (m *cudaV41AlignedMatrix) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.users != 0 {
		return errors.New("V4.1 aligned matrix: evaluators still live")
	}
	m.closing = true
	m.ready = false
	if m.module == 0 && m.aligned.Ptr() == 0 {
		m.raw = cudamem.Slice[byte]{}
		return nil
	}
	if err := m.r.device.WithContext(func() error { return syncStream(m.r.stream()) }); err != nil {
		return err
	}
	if err := m.aligned.Free(); err != nil {
		return err
	}
	m.aligned = cudamem.Slice[byte]{}
	if m.module != 0 {
		if err := m.r.device.WithContext(m.module.Close); err != nil {
			return err
		}
		m.module = 0
	}
	m.raw = cudamem.Slice[byte]{}
	return nil
}

// Eval executes the named canonical activation route synchronously. The caller
// applies BF16 at the graph boundary. Runtime failure invalidates the owner;
// failed drain retains borrow obligations until Reset/Close succeeds.
func (s *cudaV41AlignedQ8) Eval(out, x cudamem.Slice[float32]) error {
	if s == nil {
		return errors.New("V4.1 aligned Q8: closed")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	// All evaluators use the foundation stream. Serialize complete submit/drain
	// sequences so another request cannot be mistaken for this request's work.
	if s.matrix != nil {
		s.matrix.mu.Lock()
		defer s.matrix.mu.Unlock()
	}
	if s.module == 0 || s.closing {
		return errors.New("V4.1 aligned Q8: closed")
	}
	if !s.valid {
		return errors.New("V4.1 aligned Q8: reset required")
	}
	k, m := s.descriptor.Dimensions[0], s.descriptor.Dimensions[1]
	if uint64(x.Len()) != k || uint64(out.Len()) != m {
		return errors.New("V4.1 aligned Q8: invalid operands")
	}
	if err := cudaV41AlignedDeviceRange(s.r, x.Ptr(), k*4); err != nil {
		return err
	}
	if err := cudaV41AlignedDeviceRange(s.r, out.Ptr(), m*4); err != nil {
		return err
	}
	type extent struct{ ptr, n uint64 }
	views := []extent{{uint64(x.Ptr()), k * 4}, {uint64(out.Ptr()), m * 4}, {uint64(s.aligned.Ptr()), uint64(s.aligned.Len())}, {uint64(s.activation.Ptr()), uint64(s.activation.Len())}}
	if s.matrix != nil && s.matrix.raw.Ptr() != 0 {
		views = append(views, extent{uint64(s.matrix.raw.Ptr()), uint64(s.matrix.raw.Len())})
	}
	for i, a := range views {
		if a.ptr == 0 || a.ptr > math.MaxUint64-a.n {
			return errors.New("V4.1 aligned Q8: invalid range")
		}
		for _, b := range views[:i] {
			if a.ptr < b.ptr+b.n && b.ptr < a.ptr+a.n {
				return errors.New("V4.1 aligned Q8: overlapping operands")
			}
		}
	}
	s.valid = false
	s.pending = []cudamem.Slice[float32]{out, x}
	err := s.r.device.WithContext(func() error {
		if e := cudalaunch.Kernel(s.quantize).Grid(uint32((k+255)/256), 1, 1).Block(256, 1, 1).On(s.r.stream()).Launch(s.activation, x, uint32(k)); e != nil {
			return e
		}
		return cudalaunch.Kernel(s.matvec).Grid(uint32((m+uint64(s.warps)-1)/uint64(s.warps)), 1, 1).Block(s.warps*32, 1, 1).On(s.r.stream()).Launch(out, s.aligned, s.activation, uint32(m), uint32(k/32), s.scaleBytes)
	})
	drain := s.r.device.WithContext(func() error { return syncStream(s.r.stream()) })
	if drain == nil {
		s.pending = nil
	}
	if err != nil || drain != nil {
		return fmt.Errorf("evaluate V4.1 aligned Q8: %w", errors.Join(err, drain))
	}
	s.valid = true
	return nil
}

func (s *cudaV41AlignedQ8) Reset() error {
	if s == nil {
		return errors.New("V4.1 aligned Q8: closed")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.matrix != nil {
		s.matrix.mu.Lock()
		defer s.matrix.mu.Unlock()
	}
	if s.module == 0 || s.closing {
		return errors.New("V4.1 aligned Q8: closed")
	}
	if !s.ready {
		return errors.New("V4.1 aligned Q8: initialization incomplete; close required")
	}
	s.valid = false
	if e := s.r.device.WithContext(func() error { return syncStream(s.r.stream()) }); e != nil {
		return e
	}
	s.pending = nil
	s.pendingRaw = cudamem.Slice[byte]{}
	s.valid = true
	return nil
}

func (s *cudaV41AlignedQ8) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closing = true
	s.valid = false
	if s.matrix != nil {
		m := s.matrix
		m.mu.Lock()
		if e := s.r.device.WithContext(func() error { return syncStream(s.r.stream()) }); e != nil {
			m.mu.Unlock()
			return e
		}
		if e := s.activation.Free(); e != nil {
			m.mu.Unlock()
			return e
		}
		s.activation = cudamem.Slice[byte]{}
		s.pending = nil
		s.pendingRaw = cudamem.Slice[byte]{}
		s.module = 0
		s.aligned = cudamem.Slice[byte]{}
		s.matrix = nil
		m.users--
		m.mu.Unlock()
	}
	if s.ownedMatrix != nil {
		if e := s.ownedMatrix.Close(); e != nil {
			return e
		}
		s.ownedMatrix = nil
	}
	return nil
}
