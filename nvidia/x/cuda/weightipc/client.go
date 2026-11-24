//go:build !windows

package weightipc

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"sync"
	"time"

	"golang.org/x/sys/unix"
)

// Tensor identifies one tensor sliced from a mapped GPU weight slab.
type Tensor struct {
	Ptr  DevicePtr
	Desc TensorDesc
}

type clientConfig struct {
	drv           Driver
	hasDevice     bool
	device        int
	deviceUUID    string
	timeout       time.Duration
	verifyDigests bool
	allowRW       bool
}

// ClientOption configures a [Client] opened with [Open].
type ClientOption func(*clientConfig)

// WithDriver sets the CUDA driver backend (defaults to [DefaultDriver]).
func WithDriver(d Driver) ClientOption {
	return func(c *clientConfig) { c.drv = d }
}

// WithDevice restricts the client to attach only manifests targeting ordinal.
func WithDevice(ordinal int) ClientOption {
	return func(c *clientConfig) {
		c.hasDevice = true
		c.device = ordinal
	}
}

// WithDeviceUUID restricts the client to attach only manifests matching uuid.
func WithDeviceUUID(uuid string) ClientOption {
	return func(c *clientConfig) { c.deviceUUID = uuid }
}

// WithTimeout bounds AF_UNIX dial and read operations (default 10s).
func WithTimeout(d time.Duration) ClientOption {
	return func(c *clientConfig) { c.timeout = d }
}

// WithVerifyDigests controls whether Attach verifies slab and tensor SHA-256
// digests before returning (default true).
func WithVerifyDigests(v bool) ClientOption {
	return func(c *clientConfig) { c.verifyDigests = v }
}

// WithAllowReadWrite permits mapping VMM slabs with PROT_READWRITE when the
// manifest requests AccessReadWrite. By default (false), VMM slabs are always
// mapped with PROT_READ.
func WithAllowReadWrite(v bool) ClientOption {
	return func(c *clientConfig) { c.allowRW = v }
}

type mappingKey struct {
	device int
	key    string
}

type slabMapping struct {
	key    mappingKey
	mode   Mode
	access Access
	ptr    DevicePtr
	size   int64
	refs   int
}

// Client manages deduplicated, reference-counted GPU slab mappings across one
// or more weight daemon attachments.
type Client struct {
	cfg clientConfig
	drv Driver

	mu          sync.Mutex
	closed      bool
	mappings    map[mappingKey]*slabMapping
	attachments map[*Attachment]struct{}
	tensors     map[string]Tensor
}

// Open creates a new Client with the given options.
func Open(opts ...ClientOption) (*Client, error) {
	cfg := clientConfig{
		timeout:       10 * time.Second,
		verifyDigests: true,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if cfg.hasDevice && cfg.device < 0 {
		return nil, fmt.Errorf("weightipc: negative device ordinal %d", cfg.device)
	}
	if cfg.timeout <= 0 {
		cfg.timeout = 10 * time.Second
	}
	drv := cfg.drv
	if drv == nil {
		drv = DefaultDriver()
	}
	return &Client{
		cfg:         cfg,
		drv:         drv,
		mappings:    make(map[mappingKey]*slabMapping),
		attachments: make(map[*Attachment]struct{}),
		tensors:     make(map[string]Tensor),
	}, nil
}

// Attach connects to target, which may be an AF_UNIX socket path serving
// fetch_state_json or a StateManifest JSON file path.
func (c *Client) Attach(target string) (*Attachment, error) {
	if target == "" {
		return nil, errors.New("weightipc: empty attach target")
	}
	fi, err := os.Stat(target)
	if err != nil {
		return nil, fmt.Errorf("weightipc: stat %s: %w", target, err)
	}
	if fi.Mode()&os.ModeSocket != 0 {
		return c.attachUnix(target)
	}
	m, err := ReadManifest(target)
	if err != nil {
		return nil, err
	}
	return c.AttachManifest(m, nil)
}

func (c *Client) attachUnix(sockPath string) (*Attachment, error) {
	rawConn, err := net.DialTimeout("unix", sockPath, c.cfg.timeout)
	if err != nil {
		return nil, fmt.Errorf("weightipc: dial %s: %w", sockPath, err)
	}
	conn := rawConn.(*net.UnixConn)
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(c.cfg.timeout))

	if err := sendFetchRequest(conn); err != nil {
		return nil, fmt.Errorf("weightipc: send fetch_state_json to %s: %w", sockPath, err)
	}
	payload, fds, err := recvStateResponse(conn)
	if err != nil {
		return nil, fmt.Errorf("weightipc: receive state from %s: %w", sockPath, err)
	}
	defer func() {
		for _, fd := range fds {
			_ = unix.Close(fd)
		}
	}()

	var m StateManifest
	if err := json.Unmarshal(payload, &m); err != nil {
		return nil, fmt.Errorf("weightipc: decode state from %s: %w", sockPath, err)
	}
	return c.AttachManifest(&m, fds)
}

// AttachManifest validates m fail-closed, deduplicates and maps its slabs, and
// optionally verifies SHA-256 digests. Callers retain ownership of fds and may
// close them after AttachManifest returns.
func (c *Client) AttachManifest(m *StateManifest, fds []int) (*Attachment, error) {
	if err := m.Validate(); err != nil {
		return nil, err
	}
	if c.cfg.hasDevice && m.DeviceOrdinal != c.cfg.device {
		return nil, fmt.Errorf("weightipc: manifest device %d != client device %d", m.DeviceOrdinal, c.cfg.device)
	}
	if c.cfg.deviceUUID != "" && m.DeviceUUID != "" && m.DeviceUUID != c.cfg.deviceUUID {
		return nil, fmt.Errorf("weightipc: manifest device_uuid %q != client device_uuid %q", m.DeviceUUID, c.cfg.deviceUUID)
	}
	actualUUID, err := c.drv.DeviceUUID(m.DeviceOrdinal)
	if err != nil {
		return nil, fmt.Errorf("weightipc: query device %d uuid: %w", m.DeviceOrdinal, err)
	}
	if m.DeviceUUID != "" && actualUUID != "" && m.DeviceUUID != actualUUID {
		return nil, fmt.Errorf("weightipc: manifest device_uuid %q != device %d uuid %q",
			m.DeviceUUID, m.DeviceOrdinal, actualUUID)
	}
	if c.cfg.deviceUUID != "" && actualUUID != "" && c.cfg.deviceUUID != actualUUID {
		return nil, fmt.Errorf("weightipc: client device_uuid %q != device %d uuid %q",
			c.cfg.deviceUUID, m.DeviceOrdinal, actualUUID)
	}

	slabs := m.effectiveSlabs()
	acquired := make([]*slabMapping, 0, len(slabs))
	releaseAcquired := func() {
		c.mu.Lock()
		defer c.mu.Unlock()
		for _, sm := range acquired {
			c.releaseMappingLocked(sm)
		}
	}

	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil, errors.New("weightipc: client is closed")
	}
	for _, slab := range slabs {
		sm, err := c.acquireSlabLocked(m.DeviceOrdinal, slab, fds)
		if err != nil {
			for _, prev := range acquired {
				c.releaseMappingLocked(prev)
			}
			c.mu.Unlock()
			return nil, err
		}
		acquired = append(acquired, sm)
	}
	c.mu.Unlock()

	idx := make(map[string]Tensor, len(m.Tensors))
	for _, td := range m.Tensors {
		sm := acquired[td.SlabIndex]
		idx[td.Name] = Tensor{
			Ptr:  sm.ptr + DevicePtr(td.Offset),
			Desc: td,
		}
	}

	att := &Attachment{
		client:   c,
		manifest: *m,
		slabs:    slabs,
		mappings: acquired,
		tensors:  idx,
	}

	if c.cfg.verifyDigests {
		if err := att.Verify(); err != nil {
			releaseAcquired()
			return nil, err
		}
	}

	c.mu.Lock()
	if c.closed {
		for _, sm := range acquired {
			c.releaseMappingLocked(sm)
		}
		c.mu.Unlock()
		return nil, errors.New("weightipc: client closed during attach")
	}
	c.attachments[att] = struct{}{}
	for name, t := range idx {
		c.tensors[name] = t
	}
	c.mu.Unlock()
	return att, nil
}

func (c *Client) acquireSlabLocked(device int, slab SlabDesc, fds []int) (*slabMapping, error) {
	switch slab.Mode {
	case ModeIPC:
		h, err := ParseIPCHandleBase64(slab.IPCHandleB64)
		if err != nil {
			return nil, fmt.Errorf("weightipc: slab %d: %w", slab.Index, err)
		}
		key := mappingKey{device: device, key: "ipc:" + h.Base64()}
		if existing, ok := c.mappings[key]; ok {
			existing.refs++
			return existing, nil
		}
		ptr, err := c.drv.OpenIPC(device, h)
		if err != nil {
			return nil, fmt.Errorf("weightipc: open ipc slab %d: %w", slab.Index, err)
		}
		sm := &slabMapping{
			key:    key,
			mode:   ModeIPC,
			access: slab.Access,
			ptr:    ptr,
			size:   slab.SlabBytes,
			refs:   1,
		}
		c.mappings[key] = sm
		return sm, nil

	case ModeVMM:
		if slab.FDIndex < 0 || slab.FDIndex >= len(fds) {
			return nil, fmt.Errorf("weightipc: slab %d requires fd_index %d, got %d fds", slab.Index, slab.FDIndex, len(fds))
		}
		fd := fds[slab.FDIndex]
		access := AccessReadOnly
		if slab.Access == AccessReadWrite && c.cfg.allowRW {
			access = AccessReadWrite
		}
		handleKey, err := vmmHandleKey(slab, fd, access)
		if err != nil {
			return nil, err
		}
		key := mappingKey{device: device, key: handleKey}
		if existing, ok := c.mappings[key]; ok {
			existing.refs++
			return existing, nil
		}
		ptr, err := c.drv.ImportVMM(device, fd, slab.SlabBytes, access)
		if err != nil {
			return nil, fmt.Errorf("weightipc: import vmm slab %d: %w", slab.Index, err)
		}
		sm := &slabMapping{
			key:    key,
			mode:   ModeVMM,
			access: access,
			ptr:    ptr,
			size:   slab.SlabBytes,
			refs:   1,
		}
		c.mappings[key] = sm
		return sm, nil

	default:
		return nil, fmt.Errorf("weightipc: unsupported slab mode %q", slab.Mode)
	}
}

func vmmHandleKey(slab SlabDesc, fd int, access Access) (string, error) {
	if slab.SlabSHA256 != "" {
		return fmt.Sprintf("vmm:%s:%s:%d", access, slab.SlabSHA256, slab.SlabBytes), nil
	}
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		return "", fmt.Errorf("weightipc: fstat vmm fd: %w", err)
	}
	return fmt.Sprintf("vmm:%s:%d:%d:%d", access, st.Dev, st.Ino, slab.SlabBytes), nil
}

func (c *Client) releaseMappingLocked(sm *slabMapping) error {
	sm.refs--
	if sm.refs > 0 {
		return nil
	}
	delete(c.mappings, sm.key)
	if sm.mode == ModeIPC {
		return c.drv.CloseIPC(sm.ptr)
	}
	return c.drv.UnmapVMM(sm.ptr, sm.size)
}

// Tensor returns the mapped device pointer and metadata for the named tensor.
func (c *Client) Tensor(name string) (Tensor, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return Tensor{}, errors.New("weightipc: client is closed")
	}
	t, ok := c.tensors[name]
	if !ok {
		return Tensor{}, fmt.Errorf("weightipc: tensor %q not found", name)
	}
	return t, nil
}

// Close closes all active attachments and unmaps all deduplicated GPU slabs.
func (c *Client) Close() error {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil
	}
	c.closed = true
	atts := make([]*Attachment, 0, len(c.attachments))
	for att := range c.attachments {
		atts = append(atts, att)
	}
	c.attachments = nil
	c.tensors = nil
	c.mu.Unlock()

	var errs []error
	for _, att := range atts {
		if err := att.closeMappings(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// Attachment represents one client attachment to a weight daemon manifest.
type Attachment struct {
	client   *Client
	manifest StateManifest
	slabs    []SlabDesc
	mappings []*slabMapping
	tensors  map[string]Tensor

	closeOnce sync.Once
}

// Manifest returns a shallow copy of the attached StateManifest.
func (a *Attachment) Manifest() StateManifest {
	return a.manifest
}

// Tensor looks up name in this attachment.
func (a *Attachment) Tensor(name string) (Tensor, error) {
	t, ok := a.tensors[name]
	if !ok {
		return Tensor{}, fmt.Errorf("weightipc: tensor %q not in attachment", name)
	}
	return t, nil
}

// ReadBytes copies tensor name from GPU memory into a host byte slice.
func (a *Attachment) ReadBytes(name string) ([]byte, error) {
	t, err := a.Tensor(name)
	if err != nil {
		return nil, err
	}
	out := make([]byte, t.Desc.NBytes)
	if err := a.client.drv.CopyDtoH(out, t.Ptr); err != nil {
		return nil, fmt.Errorf("weightipc: copy tensor %q from GPU: %w", name, err)
	}
	return out, nil
}

// Verify checks slab and per-tensor SHA-256 digests against GPU memory.
func (a *Attachment) Verify() error {
	var maxChunk int64
	for _, slab := range a.slabs {
		n := slab.DataBytes
		if n == 0 {
			n = slab.SlabBytes
		}
		if n > maxChunk {
			maxChunk = n
		}
	}
	for _, td := range a.manifest.Tensors {
		if td.NBytes > maxChunk {
			maxChunk = td.NBytes
		}
	}
	if maxChunk <= 0 {
		return nil
	}
	buf := make([]byte, min(int64(copyChunkBytes), maxChunk))
	for i, slab := range a.slabs {
		if slab.SlabSHA256 == "" {
			continue
		}
		hashLen := slab.DataBytes
		if hashLen == 0 {
			hashLen = slab.SlabBytes
		}
		h := sha256.New()
		ptr := a.mappings[i].ptr
		var off int64
		for off < hashLen {
			n := min(int64(len(buf)), hashLen-off)
			if err := a.client.drv.CopyDtoH(buf[:n], ptr+DevicePtr(off)); err != nil {
				return fmt.Errorf("weightipc: verify slab %d read: %w", i, err)
			}
			_, _ = h.Write(buf[:n])
			off += n
		}
		got := hex.EncodeToString(h.Sum(nil))
		if got != slab.SlabSHA256 {
			return fmt.Errorf("weightipc: slab %d sha256 mismatch: got %s, want %s", i, got, slab.SlabSHA256)
		}
	}

	for _, td := range a.manifest.Tensors {
		if td.SHA256 == "" {
			continue
		}
		sm := a.mappings[td.SlabIndex]
		h := sha256.New()
		var off int64
		for off < td.NBytes {
			n := min(int64(len(buf)), td.NBytes-off)
			if err := a.client.drv.CopyDtoH(buf[:n], sm.ptr+DevicePtr(td.Offset+off)); err != nil {
				return fmt.Errorf("weightipc: verify tensor %q read: %w", td.Name, err)
			}
			_, _ = h.Write(buf[:n])
			off += n
		}
		got := hex.EncodeToString(h.Sum(nil))
		if got != td.SHA256 {
			return fmt.Errorf("weightipc: tensor %q sha256 mismatch: got %s, want %s", td.Name, got, td.SHA256)
		}
	}
	return nil
}

// Close detaches this attachment and decrements slab reference counts. Slabs
// are unmapped only when their reference count reaches zero.
func (a *Attachment) Close() error {
	var err error
	a.closeOnce.Do(func() {
		c := a.client
		c.mu.Lock()
		delete(c.attachments, a)
		if !c.closed {
			// Rebuild client tensor index from remaining attachments.
			c.tensors = make(map[string]Tensor)
			for other := range c.attachments {
				for name, t := range other.tensors {
					c.tensors[name] = t
				}
			}
		}
		var errs []error
		for _, sm := range a.mappings {
			if e := c.releaseMappingLocked(sm); e != nil {
				errs = append(errs, e)
			}
		}
		c.mu.Unlock()
		err = errors.Join(errs...)
	})
	return err
}

func (a *Attachment) closeMappings() error {
	var err error
	a.closeOnce.Do(func() {
		c := a.client
		c.mu.Lock()
		var errs []error
		for _, sm := range a.mappings {
			if e := c.releaseMappingLocked(sm); e != nil {
				errs = append(errs, e)
			}
		}
		c.mu.Unlock()
		err = errors.Join(errs...)
	})
	return err
}
