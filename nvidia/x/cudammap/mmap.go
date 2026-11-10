package cudammap

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"sync"
	"syscall"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// Format identifies a supported model weight container format.
type Format string

const (
	// FormatSafetensors identifies a Hugging Face .safetensors container.
	FormatSafetensors Format = "safetensors"
	// FormatGGUF identifies a GGML Universal Format (.gguf) v2 or v3 container.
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
	ggufDefaultAlignment  = 32
	maxSafetensorsHdrSize = 100 << 20 // 100 MiB sanity cap
	maxGGUFCount          = 1 << 20   // 1M entries sanity cap
	maxGGUFDims           = 16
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

// InspectLayout parses the header of a .safetensors or .gguf (v2/v3) model file
// and returns its verified tensor layout without retaining a mapping.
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
		return nil, fmt.Errorf("cudammap: %s is a directory: %w", path, cudaerrors.ErrUnsupported)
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
	data          []byte
	layout        *LayoutReport
	byName        map[string]TensorSpan
	deviceBound   bool
	baseDevicePtr uint64
	regFlags      uint32
	// reg is the live cuMemHostRegister registration made by Register;
	// it is zero after BindDevice alone.
	reg    cudamem.Slice[byte]
	closed bool
}

// MapReadOnly validates the container layout of path and maps the file
// read-only into the process's address space.
func MapReadOnly(path string) (*MappedFile, error) {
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
		return nil, fmt.Errorf("cudammap: %s is a directory: %w", path, cudaerrors.ErrUnsupported)
	}
	fileSize := info.Size()
	pageSize := hostPageSize()

	layout, err := inspectOpenFile(f, path, fileSize, pageSize)
	if err != nil {
		return nil, err
	}
	if fileSize <= 0 {
		return nil, fmt.Errorf("cudammap: cannot mmap empty file %s", path)
	}

	data, err := syscall.Mmap(int(f.Fd()), 0, int(fileSize), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("cudammap: mmap %s (%d bytes): %w", path, fileSize, err)
	}

	byName := make(map[string]TensorSpan, len(layout.Tensors))
	for _, t := range layout.Tensors {
		byName[t.Name] = t
	}

	return &MappedFile{
		data:   data,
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

// TensorBytes returns a zero-copy slice of the mapped file backing the named
// tensor along with its TensorSpan. Callers must not mutate the returned slice
// or access it after Close is called.
func (m *MappedFile) TensorBytes(name string) ([]byte, TensorSpan, error) {
	if m == nil {
		return nil, TensorSpan{}, errors.New("cudammap: nil MappedFile")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.closed || m.data == nil {
		return nil, TensorSpan{}, errors.New("cudammap: mapped file is closed")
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

	if m.closed {
		return errors.New("cudammap: mapped file is closed")
	}
	const required = MemHostRegisterDeviceMap | MemHostRegisterReadOnly
	const allowed = MemHostRegisterPortable | MemHostRegisterDeviceMap | MemHostRegisterIoMemory | MemHostRegisterReadOnly
	if flags&^allowed != 0 || flags&required != required {
		return fmt.Errorf("cudammap: registration flags 0x%x require DEVICEMAP|READ_ONLY (0x%x): %w",
			flags, required, cudaerrors.ErrUnsupported)
	}
	if baseDevicePtr == 0 {
		return fmt.Errorf("cudammap: bind device with null base pointer: %w", cudaerrors.ErrHardwarePending)
	}
	if int64(baseDevicePtr)%int64(m.layout.PageSize) != 0 {
		return fmt.Errorf("cudammap: base device pointer 0x%x is not aligned to page size %d: %w",
			baseDevicePtr, m.layout.PageSize, cudaerrors.ErrUnsupported)
	}
	m.deviceBound = true
	m.baseDevicePtr = baseDevicePtr
	m.regFlags = flags
	return nil
}

// DevicePtr returns the zero-copy CUDA device address for the named tensor.
// When no CUDA device has been bound via BindDevice, DevicePtr wraps
// cudaerrors.ErrHardwarePending.
func (m *MappedFile) DevicePtr(name string) (uint64, error) {
	if m == nil {
		return 0, errors.New("cudammap: nil MappedFile")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.closed {
		return 0, errors.New("cudammap: mapped file is closed")
	}
	span, ok := m.byName[name]
	if !ok {
		if !m.deviceBound {
			return 0, fmt.Errorf("cudammap: resolve device pointer for %s: %w", name, cudaerrors.ErrHardwarePending)
		}
		return 0, fmt.Errorf("cudammap: tensor %q not found", name)
	}
	if !m.deviceBound {
		return 0, fmt.Errorf("cudammap: resolve device pointer for %s: %w", name, cudaerrors.ErrHardwarePending)
	}
	return m.baseDevicePtr + uint64(span.FileOffset), nil
}

// Close unmaps the file from the process's address space. Close is idempotent.
func (m *MappedFile) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.closed {
		return nil
	}
	m.closed = true
	m.deviceBound = false
	m.baseDevicePtr = 0
	var errs []error
	if m.reg.Ptr() != 0 {
		// The device mapping must go before the host mapping it aliases.
		if err := m.reg.Free(); err != nil {
			errs = append(errs, fmt.Errorf("cudammap: unregister: %w", err))
		}
	}
	m.reg = cudamem.Slice[byte]{}
	if m.data != nil {
		data := m.data
		m.data = nil
		if err := syscall.Munmap(data); err != nil {
			errs = append(errs, fmt.Errorf("cudammap: munmap: %w", err))
		}
	}
	return errors.Join(errs...)
}

// Register maps the whole file into dev's address space with
// cuMemHostRegister and binds the result as BindDevice does, so [DevicePtr]
// and [MappedFile.DeviceSlice] resolve tensors with no device allocation and
// no copy. [MappedFile.Close] unregisters the range before unmapping it.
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
	flags, err := registrationFlags(dev.Attribute)
	if err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed || m.data == nil {
		return errors.New("cudammap: mapped file is closed")
	}
	if m.deviceBound {
		return errors.New("cudammap: mapped file is already bound to a device")
	}
	reg, err := cudamem.RegisterHost(dev, m.data, flags)
	if err != nil {
		return fmt.Errorf("cudammap: %w", err)
	}
	m.reg = reg
	m.deviceBound = true
	m.baseDevicePtr = uint64(reg.Ptr())
	m.regFlags = flags
	return nil
}

// DeviceSlice returns the registered device view of the named tensor's bytes.
// It wraps [cudaerrors.ErrHardwarePending] until Register succeeds. The slice
// is valid until Close; freeing it unregisters the whole file.
func (m *MappedFile) DeviceSlice(name string) (cudamem.Slice[byte], error) {
	if m == nil {
		return cudamem.Slice[byte]{}, errors.New("cudammap: nil MappedFile")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return cudamem.Slice[byte]{}, errors.New("cudammap: mapped file is closed")
	}
	if m.reg.Ptr() == 0 {
		return cudamem.Slice[byte]{}, fmt.Errorf("cudammap: device slice for %s: %w", name, cudaerrors.ErrHardwarePending)
	}
	span, ok := m.byName[name]
	if !ok {
		return cudamem.Slice[byte]{}, fmt.Errorf("cudammap: tensor %q not found", name)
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
			return 0, fmt.Errorf("cudammap: device lacks %v: %w", a, cudaerrors.ErrUnsupported)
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
		return 0, fmt.Errorf("cudammap: device reads host memory over a non-coherent bus (not integrated, no host page tables): %w", cudaerrors.ErrUnsupported)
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
	return 0, fmt.Errorf("cudammap: device cannot register read-only host memory: %w", cudaerrors.ErrUnsupported)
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
			path, fileSize, cudaerrors.ErrUnsupported)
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
			return nil, fmt.Errorf("cudammap: %s lacks GGUF magic header: %w", path, cudaerrors.ErrUnsupported)
		}
		return inspectSafetensors(r, path, fileSize, pageSize, hdrLen)
	}

	return nil, fmt.Errorf("cudammap: unrecognized model container format in %s: %w", path, cudaerrors.ErrUnsupported)
}

type safetensorsRawEntry struct {
	DType       string    `json:"dtype"`
	Shape       []int     `json:"shape"`
	DataOffsets *[2]int64 `json:"data_offsets"`
}

func inspectSafetensors(r io.ReaderAt, path string, fileSize int64, pageSize int, hdrLen uint64) (*LayoutReport, error) {
	if hdrLen == 0 {
		return nil, fmt.Errorf("cudammap: empty safetensors header in %s", path)
	}
	if hdrLen > maxSafetensorsHdrSize {
		return nil, fmt.Errorf("cudammap: safetensors header length %d exceeds limit %d in %s: %w",
			hdrLen, maxSafetensorsHdrSize, path, cudaerrors.ErrUnsupported)
	}
	if uint64(fileSize) < 8+hdrLen {
		return nil, fmt.Errorf("cudammap: truncated safetensors header in %s: need %d bytes, file has %d",
			path, 8+hdrLen, fileSize)
	}

	hdrBuf := make([]byte, int(hdrLen))
	if _, err := r.ReadAt(hdrBuf, 8); err != nil {
		return nil, fmt.Errorf("cudammap: read safetensors header in %s: %w", path, err)
	}
	trimmed := bytes.TrimLeft(hdrBuf, " \t\r\n")
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, fmt.Errorf("cudammap: invalid safetensors JSON header in %s: %w", path, cudaerrors.ErrUnsupported)
	}

	var rawMap map[string]json.RawMessage
	if err := json.Unmarshal(hdrBuf, &rawMap); err != nil {
		return nil, fmt.Errorf("cudammap: parse safetensors JSON header in %s: %w", path, err)
	}

	dataSectionOffset := int64(8 + hdrLen)
	ps := int64(pageSize)
	spans := make([]TensorSpan, 0, len(rawMap))

	for name, raw := range rawMap {
		if name == "__metadata__" {
			continue
		}
		var entry safetensorsRawEntry
		if err := json.Unmarshal(raw, &entry); err != nil {
			return nil, fmt.Errorf("cudammap: parse tensor %q metadata in %s: %w", name, path, err)
		}
		if entry.DType == "" {
			return nil, fmt.Errorf("cudammap: tensor %q missing dtype in %s", name, path)
		}
		elemBytes, ok := safetensorsDTypeSize(entry.DType)
		if !ok {
			return nil, fmt.Errorf("cudammap: tensor %q has unsupported safetensors dtype %q: %w",
				name, entry.DType, cudaerrors.ErrUnsupported)
		}
		if entry.DataOffsets == nil {
			return nil, fmt.Errorf("cudammap: tensor %q missing data_offsets in %s", name, path)
		}
		start, end := entry.DataOffsets[0], entry.DataOffsets[1]
		if start < 0 || end < start {
			return nil, fmt.Errorf("cudammap: tensor %q has invalid data_offsets [%d, %d] in %s",
				name, start, end, path)
		}
		byteLen := end - start
		numElems, err := shapeElementCount(entry.Shape)
		if err != nil {
			return nil, fmt.Errorf("cudammap: tensor %q shape %v in %s: %w", name, entry.Shape, path, err)
		}
		wantBytes := numElems * elemBytes
		if byteLen != wantBytes {
			return nil, fmt.Errorf("cudammap: tensor %q byte length %d does not match shape %v * dtype %s (%d bytes)",
				name, byteLen, entry.Shape, entry.DType, wantBytes)
		}

		absOffset := dataSectionOffset + start
		if absOffset+byteLen > fileSize {
			return nil, fmt.Errorf("cudammap: tensor %q span [%d:%d] exceeds file size %d in %s",
				name, absOffset, absOffset+byteLen, fileSize, path)
		}
		aligned := (absOffset / ps) * ps
		spans = append(spans, TensorSpan{
			Name:              name,
			DType:             entry.DType,
			Shape:             append([]int(nil), entry.Shape...),
			FileOffset:        absOffset,
			ByteLen:           byteLen,
			PageAlignedOffset: aligned,
			PageHeadPad:       absOffset - aligned,
		})
	}

	sort.Slice(spans, func(i, j int) bool {
		if spans[i].FileOffset != spans[j].FileOffset {
			return spans[i].FileOffset < spans[j].FileOffset
		}
		return spans[i].Name < spans[j].Name
	})

	return &LayoutReport{
		Format:            FormatSafetensors,
		FileSize:          fileSize,
		DataSectionOffset: dataSectionOffset,
		PageSize:          pageSize,
		Tensors:           spans,
	}, nil
}

func safetensorsDTypeSize(dtype string) (int64, bool) {
	switch strings.ToUpper(dtype) {
	case "BOOL", "U8", "I8", "F8_E4M3", "F8_E5M2":
		return 1, true
	case "F16", "BF16", "I16", "U16":
		return 2, true
	case "F32", "I32", "U32":
		return 4, true
	case "F64", "I64", "U64":
		return 8, true
	default:
		return 0, false
	}
}

func shapeElementCount(shape []int) (int64, error) {
	if len(shape) == 0 {
		return 1, nil
	}
	total := int64(1)
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("negative dimension %d", d)
		}
		total *= int64(d)
	}
	return total, nil
}

// GGUF binary parser state.
type ggufCursor struct {
	r        io.ReaderAt
	fileSize int64
	pos      int64
}

func (c *ggufCursor) readBytes(n int64) ([]byte, error) {
	if n < 0 || c.pos+n > c.fileSize {
		return nil, fmt.Errorf("truncated GGUF stream at offset %d (need %d bytes, file size %d)",
			c.pos, n, c.fileSize)
	}
	buf := make([]byte, int(n))
	if _, err := c.r.ReadAt(buf, c.pos); err != nil {
		return nil, err
	}
	c.pos += n
	return buf, nil
}

func (c *ggufCursor) skip(n int64) error {
	if n < 0 || c.pos+n > c.fileSize {
		return fmt.Errorf("truncated GGUF stream at offset %d (skip %d bytes exceeds file size %d)",
			c.pos, n, c.fileSize)
	}
	c.pos += n
	return nil
}

func (c *ggufCursor) readU32() (uint32, error) {
	b, err := c.readBytes(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (c *ggufCursor) readU64() (uint64, error) {
	b, err := c.readBytes(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

func (c *ggufCursor) readString() (string, error) {
	length, err := c.readU64()
	if err != nil {
		return "", err
	}
	if length > uint64(c.fileSize-c.pos) {
		return "", fmt.Errorf("truncated GGUF string of length %d at offset %d (file size %d)",
			length, c.pos, c.fileSize)
	}
	b, err := c.readBytes(int64(length))
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func inspectGGUF(r io.ReaderAt, path string, fileSize int64, pageSize int) (*LayoutReport, error) {
	cur := &ggufCursor{r: r, fileSize: fileSize}
	magic, err := cur.readBytes(4)
	if err != nil || string(magic) != ggufMagic {
		return nil, fmt.Errorf("cudammap: invalid GGUF magic in %s: %w", path, cudaerrors.ErrUnsupported)
	}

	version, err := cur.readU32()
	if err != nil {
		return nil, fmt.Errorf("cudammap: read GGUF version in %s: %w", path, err)
	}
	if version != 2 && version != 3 {
		return nil, fmt.Errorf("cudammap: unsupported GGUF version %d in %s (want v2 or v3): %w",
			version, path, cudaerrors.ErrUnsupported)
	}

	tensorCount, err := cur.readU64()
	if err != nil {
		return nil, fmt.Errorf("cudammap: truncated GGUF header (tensor_count) in %s: %w", path, err)
	}
	kvCount, err := cur.readU64()
	if err != nil {
		return nil, fmt.Errorf("cudammap: truncated GGUF header (metadata_kv_count) in %s: %w", path, err)
	}
	if tensorCount > maxGGUFCount || kvCount > maxGGUFCount {
		return nil, fmt.Errorf("cudammap: GGUF count overflow (tensors=%d, kv=%d) in %s",
			tensorCount, kvCount, path)
	}

	alignment := int64(ggufDefaultAlignment)
	for i := uint64(0); i < kvCount; i++ {
		key, err := cur.readString()
		if err != nil {
			return nil, fmt.Errorf("cudammap: read GGUF metadata key %d in %s: %w", i, path, err)
		}
		valType, err := cur.readU32()
		if err != nil {
			return nil, fmt.Errorf("cudammap: read GGUF metadata type for %q in %s: %w", key, path, err)
		}
		if key == "general.alignment" {
			switch valType {
			case 4: // UINT32
				v, err := cur.readU32()
				if err != nil {
					return nil, fmt.Errorf("cudammap: read general.alignment in %s: %w", path, err)
				}
				if v == 0 || (v&(v-1)) != 0 {
					return nil, fmt.Errorf("cudammap: invalid GGUF general.alignment %d in %s", v, path)
				}
				alignment = int64(v)
			case 10: // UINT64
				v, err := cur.readU64()
				if err != nil {
					return nil, fmt.Errorf("cudammap: read general.alignment in %s: %w", path, err)
				}
				if v == 0 || (v&(v-1)) != 0 || v > 1<<20 {
					return nil, fmt.Errorf("cudammap: invalid GGUF general.alignment %d in %s", v, path)
				}
				alignment = int64(v)
			default:
				return nil, fmt.Errorf("cudammap: general.alignment has unexpected GGUF type %d in %s", valType, path)
			}
			continue
		}
		if err := skipGGUFValue(cur, valType); err != nil {
			return nil, fmt.Errorf("cudammap: read GGUF metadata %q in %s: %w", key, path, err)
		}
	}

	type rawGGUFTensor struct {
		name      string
		dtype     string
		shape     []int
		relOffset int64
		byteLen   int64
	}
	rawTensors := make([]rawGGUFTensor, 0, int(tensorCount))

	for i := uint64(0); i < tensorCount; i++ {
		name, err := cur.readString()
		if err != nil {
			return nil, fmt.Errorf("cudammap: read GGUF tensor %d name in %s: %w", i, path, err)
		}
		if name == "" {
			return nil, fmt.Errorf("cudammap: empty GGUF tensor name at index %d in %s", i, path)
		}
		nDims, err := cur.readU32()
		if err != nil {
			return nil, fmt.Errorf("cudammap: read GGUF tensor %q ndims in %s: %w", name, path, err)
		}
		if nDims > maxGGUFDims {
			return nil, fmt.Errorf("cudammap: GGUF tensor %q has %d dimensions (max %d) in %s",
				name, nDims, maxGGUFDims, path)
		}
		shape := make([]int, int(nDims))
		numElems := int64(1)
		if nDims == 0 {
			numElems = 0
		}
		for d := uint32(0); d < nDims; d++ {
			dim, err := cur.readU64()
			if err != nil {
				return nil, fmt.Errorf("cudammap: read GGUF tensor %q dim %d in %s: %w", name, d, path, err)
			}
			if dim > 1<<40 {
				return nil, fmt.Errorf("cudammap: GGUF tensor %q dim %d overflow (%d) in %s", name, d, dim, path)
			}
			shape[d] = int(dim)
			numElems *= int64(dim)
		}
		ggmlType, err := cur.readU32()
		if err != nil {
			return nil, fmt.Errorf("cudammap: read GGUF tensor %q type in %s: %w", name, path, err)
		}
		relOffset, err := cur.readU64()
		if err != nil {
			return nil, fmt.Errorf("cudammap: read GGUF tensor %q offset in %s: %w", name, path, err)
		}

		dtypeName, blockElems, blockBytes, ok := ggmlTypeInfo(ggmlType)
		if !ok {
			return nil, fmt.Errorf("cudammap: GGUF tensor %q has unsupported ggml_type %d in %s: %w",
				name, ggmlType, path, cudaerrors.ErrUnsupported)
		}
		if numElems%blockElems != 0 {
			return nil, fmt.Errorf("cudammap: GGUF tensor %q element count %d not divisible by %s block size %d",
				name, numElems, dtypeName, blockElems)
		}
		byteLen := (numElems / blockElems) * blockBytes
		rawTensors = append(rawTensors, rawGGUFTensor{
			name:      name,
			dtype:     dtypeName,
			shape:     shape,
			relOffset: int64(relOffset),
			byteLen:   byteLen,
		})
	}

	dataSectionOffset := alignUp(cur.pos, alignment)
	if dataSectionOffset > fileSize {
		return nil, fmt.Errorf("cudammap: GGUF data section offset %d exceeds file size %d in %s",
			dataSectionOffset, fileSize, path)
	}

	ps := int64(pageSize)
	spans := make([]TensorSpan, len(rawTensors))
	for i, rt := range rawTensors {
		if rt.relOffset < 0 {
			return nil, fmt.Errorf("cudammap: GGUF tensor %q has negative offset %d", rt.name, rt.relOffset)
		}
		absOffset := dataSectionOffset + rt.relOffset
		if absOffset+rt.byteLen > fileSize {
			return nil, fmt.Errorf("cudammap: GGUF tensor %q span [%d:%d] exceeds file size %d in %s",
				rt.name, absOffset, absOffset+rt.byteLen, fileSize, path)
		}
		aligned := (absOffset / ps) * ps
		spans[i] = TensorSpan{
			Name:              rt.name,
			DType:             rt.dtype,
			Shape:             rt.shape,
			FileOffset:        absOffset,
			ByteLen:           rt.byteLen,
			PageAlignedOffset: aligned,
			PageHeadPad:       absOffset - aligned,
		}
	}

	return &LayoutReport{
		Format:            FormatGGUF,
		FileSize:          fileSize,
		DataSectionOffset: dataSectionOffset,
		PageSize:          pageSize,
		Tensors:           spans,
	}, nil
}

func skipGGUFValue(cur *ggufCursor, valType uint32) error {
	switch valType {
	case 0, 1, 7: // UINT8, INT8, BOOL
		return cur.skip(1)
	case 2, 3: // UINT16, INT16
		return cur.skip(2)
	case 4, 5, 6: // UINT32, INT32, FLOAT32
		return cur.skip(4)
	case 8: // STRING
		_, err := cur.readString()
		return err
	case 9: // ARRAY
		elemType, err := cur.readU32()
		if err != nil {
			return err
		}
		count, err := cur.readU64()
		if err != nil {
			return err
		}
		if count > maxGGUFCount {
			return fmt.Errorf("GGUF metadata array length %d exceeds limit", count)
		}
		for i := uint64(0); i < count; i++ {
			if err := skipGGUFValue(cur, elemType); err != nil {
				return err
			}
		}
		return nil
	case 10, 11, 12: // UINT64, INT64, FLOAT64
		return cur.skip(8)
	default:
		return fmt.Errorf("unsupported GGUF metadata value type %d: %w", valType, cudaerrors.ErrUnsupported)
	}
}

func ggmlTypeInfo(ggmlType uint32) (name string, blockElems int64, blockBytes int64, ok bool) {
	switch ggmlType {
	case 0:
		return "F32", 1, 4, true
	case 1:
		return "F16", 1, 2, true
	case 2:
		return "Q4_0", 32, 18, true
	case 3:
		return "Q4_1", 32, 20, true
	case 6:
		return "Q5_0", 32, 22, true
	case 7:
		return "Q5_1", 32, 24, true
	case 8:
		return "Q8_0", 32, 34, true
	case 9:
		return "Q8_1", 32, 36, true
	case 10:
		return "Q2_K", 256, 84, true
	case 11:
		return "Q3_K", 256, 110, true
	case 12:
		return "Q4_K", 256, 144, true
	case 13:
		return "Q5_K", 256, 176, true
	case 14:
		return "Q6_K", 256, 210, true
	case 15:
		return "Q8_K", 256, 292, true
	case 24:
		return "I8", 1, 1, true
	case 25:
		return "I16", 1, 2, true
	case 26:
		return "I32", 1, 4, true
	case 27:
		return "I64", 1, 8, true
	case 28:
		return "F64", 1, 8, true
	case 30:
		return "BF16", 1, 2, true
	default:
		return "", 0, 0, false
	}
}

func alignUp(offset, alignment int64) int64 {
	if alignment <= 1 {
		return offset
	}
	rem := offset % alignment
	if rem == 0 {
		return offset
	}
	return offset + (alignment - rem)
}
