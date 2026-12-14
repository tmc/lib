package mmap

import (
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"sync"

	"github.com/tmc/lib/gguf"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/host/sys"
)

// Format identifies a supported model weight container format.
type Format string

const (
	// FormatSafetensors identifies a Hugging Face .safetensors container.
	FormatSafetensors Format = "safetensors"
	// FormatGGUF identifies a GGML Universal Format (.gguf) version 3 container.
	FormatGGUF Format = "gguf"
)

// CUDA host-memory registration flag bits for cuMemHostRegister.
const (
	// MemHostRegisterPortable maps pinned memory across all CUDA contexts.
	MemHostRegisterPortable uint32 = 0x01
	// MemHostRegisterDeviceMap maps registered host memory into the CUDA device
	// address space for zero-copy reads (CU_MEMHOSTREGISTER_DEVICEMAP).
	MemHostRegisterDeviceMap uint32 = 0x02
	// MemHostRegisterIoMemory registers memory-mapped I/O space.
	MemHostRegisterIoMemory uint32 = 0x04
	// MemHostRegisterReadOnly registers the host range as read-only for the GPU
	// (CU_MEMHOSTREGISTER_READ_ONLY).
	MemHostRegisterReadOnly uint32 = 0x08
)

const (
	ggufMagic             = "GGUF"
	maxSafetensorsHdrSize = 100 << 20 // 100 MiB sanity cap
)

// TensorSpan describes the byte layout and host page alignment of a single
// tensor inside a mapped model file.
type TensorSpan struct {
	Name              string
	DType             string
	Shape             []int
	FileOffset        int64
	ByteLen           int64
	PageAlignedOffset int64
	PageHeadPad       int64
}

// LayoutReport summarizes the container format, file size, data section start,
// host page size, and per-tensor spans of a model file.
type LayoutReport struct {
	Format            Format
	FileSize          int64
	DataSectionOffset int64
	PageSize          int
	Tensors           []TensorSpan
}

// Tensor looks up a tensor span by name.
func (r *LayoutReport) Tensor(name string) (TensorSpan, bool) {
	if r == nil {
		return TensorSpan{}, false
	}
	for _, t := range r.Tensors {
		if t.Name == name {
			return t, true
		}
	}
	return TensorSpan{}, false
}

// InspectLayout parses the header of a .safetensors or .gguf model file and
// returns its verified tensor layout without retaining a mapping. A GGUF file
// is read by [gguf.Read], which accepts only version 3; any other version is
// an error wrapping both [gguf.ErrVersion] and [cudaerrors.ErrUnsupported].
func InspectLayout(path string) (*LayoutReport, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("cudammap: open %s: %w", path, err)
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("cudammap: stat %s: %w", path, err)
	}
	if info.IsDir() {
		return nil, fmt.Errorf("cudammap: %s is a directory: %w", path, cuda.ErrUnsupported)
	}
	fileSize := info.Size()
	pageSize := hostPageSize()

	return inspectOpenFile(f, path, fileSize, pageSize)
}

// MappedFile holds a read-only memory mapping of a model weight file along
// with its parsed layout and optional zero-copy CUDA device registration state.
// The zero value of MappedFile is not usable; construct one with [MapReadOnly].
type MappedFile struct {
	mu            sync.Mutex
	fm            *sys.File
	data          []byte // fm.Bytes()
	layout        *LayoutReport
	byName        map[string]TensorSpan
	baseDevicePtr uint64 // external registration supplied by BindDevice
	// Register owns reg. Any slice alias can close it, so always query
	// reg.Ptr instead of caching its device address.
	reg    cuda.Slice[byte]
	closed bool
	// unregister is the pending cleanup after Register or Close failed.
	// Only Close may use the mapping while cleanup is pending.
	unregister func() error
}

// MapReadOnly maps path read-only with [filemap.Open] and validates its
// container layout as [InspectLayout] does.
func MapReadOnly(path string) (*MappedFile, error) {
	fm, err := sys.Open(path)
	if err != nil {
		// A directory or an empty file is reported as InspectLayout
		// reports it.
		if _, ierr := InspectLayout(path); ierr != nil {
			return nil, ierr
		}
		return nil, fmt.Errorf("cudammap: %w", err)
	}
	layout, err := inspectOpenFile(fm, path, int64(fm.Len()), hostPageSize())
	if err != nil {
		fm.Close()
		return nil, err
	}
	byName := make(map[string]TensorSpan, len(layout.Tensors))
	for _, t := range layout.Tensors {
		byName[t.Name] = t
	}
	return &MappedFile{
		fm:     fm,
		data:   fm.Bytes(),
		layout: layout,
		byName: byName,
	}, nil
}

// Layout returns a copy of the file's parsed tensor layout report.
func (m *MappedFile) Layout() *LayoutReport {
	if m == nil || m.layout == nil {
		return nil
	}
	cp := *m.layout
	cp.Tensors = make([]TensorSpan, len(m.layout.Tensors))
	for i, t := range m.layout.Tensors {
		tCopy := t
		if t.Shape != nil {
			tCopy.Shape = append([]int(nil), t.Shape...)
		}
		cp.Tensors[i] = tCopy
	}
	return &cp
}

// checkOpen requires m.mu.
func (m *MappedFile) checkOpen() error {
	if m.closed || m.data == nil {
		return errors.New("cudammap: mapped file is closed")
	}
	if m.unregister != nil {
		return errors.New("cudammap: unregister pending, call Close")
	}
	return nil
}

// TensorBytes returns a zero-copy slice of the mapped file backing the named
// tensor along with its TensorSpan. Callers must not mutate the returned slice
// or access it after Close is called.
func (m *MappedFile) TensorBytes(name string) ([]byte, TensorSpan, error) {
	if m == nil {
		return nil, TensorSpan{}, errors.New("cudammap: nil MappedFile")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if err := m.checkOpen(); err != nil {
		return nil, TensorSpan{}, err
	}
	span, ok := m.byName[name]
	if !ok {
		return nil, TensorSpan{}, fmt.Errorf("cudammap: tensor %q not found", name)
	}
	end := span.FileOffset + span.ByteLen
	if span.FileOffset < 0 || span.ByteLen < 0 || end > int64(len(m.data)) {
		return nil, TensorSpan{}, fmt.Errorf("cudammap: tensor %q span [%d:%d] exceeds mapped size %d",
			name, span.FileOffset, end, len(m.data))
	}
	return m.data[span.FileOffset:end:end], span, nil
}

// BindDevice records a live CUDA device registration for the mapped host range.
// Flags must include MemHostRegisterDeviceMap and MemHostRegisterReadOnly;
// missing or unsupported flags wrap cudaerrors.ErrUnsupported.
func (m *MappedFile) BindDevice(baseDevicePtr uint64, flags uint32) error {
	if m == nil {
		return errors.New("cudammap: nil MappedFile")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if err := m.checkOpen(); err != nil {
		return err
	}
	if m.reg.Ptr() != 0 {
		return errors.New("cudammap: mapped file is already registered")
	}
	const required = MemHostRegisterDeviceMap | MemHostRegisterReadOnly
	const allowed = MemHostRegisterPortable | MemHostRegisterDeviceMap | MemHostRegisterIoMemory | MemHostRegisterReadOnly
	if flags&^allowed != 0 || flags&required != required {
		return fmt.Errorf("cudammap: registration flags 0x%x require DEVICEMAP|READ_ONLY (0x%x): %w",
			flags, required, cuda.ErrUnsupported)
	}
	if baseDevicePtr == 0 {
		return fmt.Errorf("cudammap: bind device with null base pointer: %w", cuda.ErrHardwarePending)
	}
	if int64(baseDevicePtr)%int64(m.layout.PageSize) != 0 {
		return fmt.Errorf("cudammap: base device pointer 0x%x is not aligned to page size %d: %w",
			baseDevicePtr, m.layout.PageSize, cuda.ErrUnsupported)
	}
	m.baseDevicePtr = baseDevicePtr
	return nil
}

// DevicePtr returns the zero-copy CUDA device address for the named tensor.
// Without a live registration or a binding from [MappedFile.BindDevice],
// DevicePtr wraps [cuda.ErrHardwarePending].
func (m *MappedFile) DevicePtr(name string) (uint64, error) {
	if m == nil {
		return 0, errors.New("cudammap: nil MappedFile")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if err := m.checkOpen(); err != nil {
		return 0, err
	}
	base := m.baseDevicePtr
	if base == 0 {
		base = uint64(m.reg.Ptr())
	}
	if base == 0 {
		return 0, fmt.Errorf("cudammap: resolve device pointer for %s: %w", name, cuda.ErrHardwarePending)
	}
	span, ok := m.byName[name]
	if !ok {
		return 0, fmt.Errorf("cudammap: tensor %q not found", name)
	}
	return base + uint64(span.FileOffset), nil
}

// Close unregisters and unmaps the file. If unregistering fails, Close
// keeps the file mapped for another call to Close. Close is idempotent.
func (m *MappedFile) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.closed {
		return nil
	}
	var errs []error
	if m.unregister == nil && m.reg.Ptr() != 0 {
		m.unregister = m.reg.Close
	}
	if m.unregister != nil {
		// The device mapping must go before the host mapping it aliases.
		if err := m.unregister(); err != nil {
			return fmt.Errorf("cudammap: unregister: %w", err)
		}
		m.unregister = nil
	}
	m.closed = true
	m.baseDevicePtr = 0
	m.reg = cuda.Slice[byte]{}
	m.data = nil
	if m.fm != nil {
		if err := m.fm.Close(); err != nil {
			errs = append(errs, fmt.Errorf("cudammap: %w", err))
		}
		m.fm = nil
	}
	return errors.Join(errs...)
}

// Register maps the whole file into dev's address space with
// cuMemHostRegister and binds the result as BindDevice does, so [DevicePtr]
// and [MappedFile.DeviceSlice] resolve tensors with no device allocation and
// no copy. [MappedFile.Close] unregisters the range before unmapping it.
// Call Close even if Register fails. If rollback is incomplete, the mapping
// cannot be used again and Close retries the cleanup.
//
// Register refuses, wrapping [cudaerrors.ErrUnsupported], a device that would
// read the mapping across a non-coherent bus: one that is neither integrated
// with host memory nor reads pageable memory through the host page tables.
// It also refuses a device that cannot map or register host memory. It never
// falls back to copying.
func (m *MappedFile) Register(dev *cuda.Device) error {
	if m == nil {
		return errors.New("cudammap: nil MappedFile")
	}
	if dev == nil {
		return errors.New("cudammap: register with nil device")
	}
	return m.register(dev, dev.Attribute, cuda.RegisterHost)
}

func (m *MappedFile) register(dev *cuda.Device, attr func(driver.DeviceAttribute) (int, error),
	registerHost func(*cuda.Device, []byte, uint32) (cuda.Slice[byte], error)) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.checkOpen(); err != nil {
		return err
	}
	if m.baseDevicePtr != 0 || m.reg.Ptr() != 0 {
		return errors.New("cudammap: mapped file is already bound to a device")
	}
	flags, err := registrationFlags(attr)
	if err != nil {
		return err
	}
	reg, err := registerHost(dev, m.data, flags)
	if err != nil {
		var cleanup io.Closer
		if errors.As(err, &cleanup) {
			m.unregister = cleanup.Close
		}
		return fmt.Errorf("cudammap: %w", err)
	}
	m.reg = reg
	return nil
}

// DeviceSlice returns the registered device view of the named tensor's bytes.
// It wraps [cudaerrors.ErrHardwarePending] until Register succeeds. The slice
// is valid until Close. Closing the slice unregisters the whole file.
func (m *MappedFile) DeviceSlice(name string) (cuda.Slice[byte], error) {
	if m == nil {
		return cuda.Slice[byte]{}, errors.New("cudammap: nil MappedFile")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.checkOpen(); err != nil {
		return cuda.Slice[byte]{}, err
	}
	if m.reg.Ptr() == 0 {
		return cuda.Slice[byte]{}, fmt.Errorf("cudammap: device slice for %s: %w", name, cuda.ErrHardwarePending)
	}
	span, ok := m.byName[name]
	if !ok {
		return cuda.Slice[byte]{}, fmt.Errorf("cudammap: tensor %q not found", name)
	}
	return m.reg.Slice(int(span.FileOffset), int(span.FileOffset+span.ByteLen)), nil
}

// registrationFlags reports the cuMemHostRegister flags that give a device
// zero-copy read access to a read-only file mapping, or why it has none.
func registrationFlags(attr func(driver.DeviceAttribute) (int, error)) (uint32, error) {
	get := func(a driver.DeviceAttribute) (bool, error) {
		v, err := attr(a)
		if err != nil {
			return false, fmt.Errorf("cudammap: query %v: %w", a, err)
		}
		return v != 0, nil
	}
	for _, a := range []driver.DeviceAttribute{
		driver.DevAttrUnifiedAddressing,
		driver.DevAttrCanMapHostMemory,
		driver.DevAttrHostRegisterSupported,
	} {
		ok, err := get(a)
		if err != nil {
			return 0, err
		}
		if !ok {
			return 0, fmt.Errorf("cudammap: device lacks %v: %w", a, cuda.ErrUnsupported)
		}
	}
	integrated, err := get(driver.DevAttrIntegrated)
	if err != nil {
		return 0, err
	}
	hostTables, err := get(driver.DevAttrPageableMemoryAccessUsesHostPageTables)
	if err != nil {
		return 0, err
	}
	if !integrated && !hostTables {
		return 0, fmt.Errorf("cudammap: device reads host memory over a non-coherent bus (not integrated, no host page tables): %w", cuda.ErrUnsupported)
	}
	readOnly, err := get(driver.DevAttrReadOnlyHostRegisterSupported)
	if err != nil {
		return 0, err
	}
	switch {
	case readOnly:
		return MemHostRegisterDeviceMap | MemHostRegisterReadOnly, nil
	case hostTables:
		// The driver requires READ_ONLY for a read-only mapping only on
		// devices that do not use the host page tables.
		return MemHostRegisterDeviceMap, nil
	}
	return 0, fmt.Errorf("cudammap: device cannot register read-only host memory: %w", cuda.ErrUnsupported)
}

func hostPageSize() int {
	ps := os.Getpagesize()
	if ps <= 0 {
		return 4096
	}
	return ps
}

func inspectOpenFile(r io.ReaderAt, path string, fileSize int64, pageSize int) (*LayoutReport, error) {
	lower := strings.ToLower(path)
	isSafetensorsExt := strings.HasSuffix(lower, ".safetensors")
	isGGUFExt := strings.HasSuffix(lower, ".gguf")

	if fileSize < 8 {
		if isSafetensorsExt || isGGUFExt {
			return nil, fmt.Errorf("cudammap: truncated header in %s (%d bytes)", path, fileSize)
		}
		return nil, fmt.Errorf("cudammap: file %s too small (%d bytes) to identify format: %w",
			path, fileSize, cuda.ErrUnsupported)
	}

	var prefix [9]byte
	nRead := 9
	if fileSize < 9 {
		nRead = int(fileSize)
	}
	if _, err := r.ReadAt(prefix[:nRead], 0); err != nil {
		return nil, fmt.Errorf("cudammap: read header prefix of %s: %w", path, err)
	}

	if string(prefix[:4]) == ggufMagic {
		return inspectGGUF(r, path, fileSize, pageSize)
	}

	hdrLen := binary.LittleEndian.Uint64(prefix[:8])
	looksLikeSafetensors := isSafetensorsExt || (nRead == 9 && prefix[8] == '{' && hdrLen > 0 && hdrLen <= maxSafetensorsHdrSize)
	if looksLikeSafetensors {
		if isGGUFExt {
			return nil, fmt.Errorf("cudammap: %s lacks GGUF magic header: %w", path, cuda.ErrUnsupported)
		}
		return inspectSafetensors(r, path, fileSize, pageSize)
	}

	return nil, fmt.Errorf("cudammap: unrecognized model container format in %s: %w", path, cuda.ErrUnsupported)
}

func inspectSafetensors(r io.ReaderAt, path string, fileSize int64, pageSize int) (*LayoutReport, error) {
	f, err := safetensors.NewFile(r, fileSize)
	if errors.Is(err, safetensors.ErrUnknownDtype) {
		return nil, fmt.Errorf("cudammap: %s: %w: %w", path, err, cuda.ErrUnsupported)
	}
	if err != nil {
		return nil, fmt.Errorf("cudammap: %s: %w", path, err)
	}
	ps := int64(pageSize)
	spans := make([]TensorSpan, len(f.Tensors))
	for i, t := range f.Tensors {
		abs := f.DataOffset() + t.Offset
		aligned := abs / ps * ps
		spans[i] = TensorSpan{
			Name:              t.Name,
			DType:             string(t.Dtype),
			Shape:             slices.Clone(t.Shape),
			FileOffset:        abs,
			ByteLen:           t.Size,
			PageAlignedOffset: aligned,
			PageHeadPad:       abs - aligned,
		}
	}
	// Zero-length tensors share an offset; order them by name.
	slices.SortStableFunc(spans, func(a, b TensorSpan) int {
		return cmp.Or(cmp.Compare(a.FileOffset, b.FileOffset), strings.Compare(a.Name, b.Name))
	})
	return &LayoutReport{
		Format:            FormatSafetensors,
		FileSize:          fileSize,
		DataSectionOffset: f.DataOffset(),
		PageSize:          pageSize,
		Tensors:           spans,
	}, nil
}

func inspectGGUF(r io.ReaderAt, path string, fileSize int64, pageSize int) (*LayoutReport, error) {
	g, err := gguf.Read(r, fileSize)
	if errors.Is(err, gguf.ErrUnsupported) {
		return nil, fmt.Errorf("cudammap: %s: %w: %w", path, err, cuda.ErrUnsupported)
	}
	if err != nil {
		return nil, fmt.Errorf("cudammap: %s: %w", path, err)
	}
	ps := int64(pageSize)
	spans := make([]TensorSpan, len(g.Tensors))
	for i, t := range g.Tensors {
		n, err := t.Bytes() // Read has checked it
		if err != nil {
			return nil, fmt.Errorf("cudammap: %s: %w", path, err)
		}
		shape := make([]int, len(t.Dimensions))
		for j, d := range t.Dimensions {
			shape[j] = int(d)
		}
		abs := int64(g.DataOffset + t.Offset)
		aligned := abs / ps * ps
		spans[i] = TensorSpan{
			Name:              t.Name,
			DType:             gguf.TypeName(t.TypeID),
			Shape:             shape,
			FileOffset:        abs,
			ByteLen:           int64(n),
			PageAlignedOffset: aligned,
			PageHeadPad:       abs - aligned,
		}
	}
	return &LayoutReport{
		Format:            FormatGGUF,
		FileSize:          fileSize,
		DataSectionOffset: int64(g.DataOffset),
		PageSize:          pageSize,
		Tensors:           spans,
	}, nil
}
