//go:build !windows

package weightipc

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"

	"golang.org/x/sys/unix"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

const copyChunkBytes = 32 << 20

// ServerConfig configures a resident GPU weight server.
type ServerConfig struct {
	// Driver is the CUDA driver backend. If nil, [DefaultDriver] is used.
	Driver Driver
	// DeviceOrdinal selects the CUDA GPU holding the resident slab.
	DeviceOrdinal int
	// Mode selects ModeVMM (default) or ModeIPC.
	Mode Mode
	// Access sets the advertised slab access mode (default AccessReadOnly).
	Access Access
	// ModelID identifies the loaded model in StateManifest.
	ModelID string
	// AlignBytes aligns every tensor inside the slab (default DefaultAlign).
	AlignBytes int64
	// AllowedUIDs optionally restricts AF_UNIX peers by UID (SO_PEERCRED on
	// Linux, LOCAL_PEERCRED on Darwin). If empty, socket 0600 permissions apply.
	AllowedUIDs []uint32
}

// Server holds a loaded safetensors checkpoint in a single GPU slab and serves
// fetch_state_json requests over an AF_UNIX socket.
type Server struct {
	cfg ServerConfig
	drv Driver

	mu           sync.Mutex
	manifest     *StateManifest
	manifestJSON []byte
	slabPtr      DevicePtr
	vmmHandle    uint64
	exportFD     int

	listener   *net.UnixListener
	socketPath string
	readyCh    chan struct{}
	readyOnce  sync.Once

	wg        sync.WaitGroup
	closeOnce sync.Once
	closed    bool
	loading   bool // LoadSafetensors in progress
}

// NewServer constructs a Server configured by cfg. Call [Server.LoadSafetensors]
// to load weights into GPU memory, then [Server.ServeUnix] or [Server.WriteManifest].
func NewServer(cfg ServerConfig) (*Server, error) {
	if cfg.DeviceOrdinal < 0 {
		return nil, fmt.Errorf("weightipc: negative device ordinal %d", cfg.DeviceOrdinal)
	}
	if cfg.Mode == "" {
		cfg.Mode = ModeVMM
	}
	if cfg.Mode != ModeVMM && cfg.Mode != ModeIPC {
		return nil, fmt.Errorf("weightipc: unsupported mode %q", cfg.Mode)
	}
	if cfg.Access == "" {
		cfg.Access = AccessReadOnly
	}
	if cfg.Access != AccessReadOnly && cfg.Access != AccessReadWrite {
		return nil, fmt.Errorf("weightipc: unsupported access %q", cfg.Access)
	}
	if cfg.AlignBytes == 0 {
		cfg.AlignBytes = DefaultAlign
	}
	if cfg.AlignBytes < 0 {
		return nil, fmt.Errorf("weightipc: negative align_bytes %d", cfg.AlignBytes)
	}
	drv := cfg.Driver
	if drv == nil {
		drv = DefaultDriver()
	}
	cfg.AllowedUIDs = slices.Clone(cfg.AllowedUIDs)
	return &Server{
		cfg:      cfg,
		drv:      drv,
		exportFD: -1,
		readyCh:  make(chan struct{}),
	}, nil
}

// Ready returns a channel that is closed once [Server.ServeUnix] has bound and
// secured the AF_UNIX listener socket.
func (s *Server) Ready() <-chan struct{} {
	return s.readyCh
}

// Manifest returns a shallow copy of the loaded StateManifest.
func (s *Server) Manifest() StateManifest {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.manifest == nil {
		return StateManifest{}
	}
	return *s.manifest
}

// LoadSafetensors opens the safetensors checkpoint in dir (optionally filtered
// by filepath.Match glob), packs tensors into a single aligned GPU slab, and
// computes per-tensor and slab SHA-256 digests.
func (s *Server) LoadSafetensors(dir, filterGlob string) error {
	if dir == "" {
		return errors.New("weightipc: model directory is required")
	}
	if filterGlob != "" {
		if _, err := filepath.Match(filterGlob, ""); err != nil {
			return fmt.Errorf("weightipc: invalid filter glob %q: %w", filterGlob, err)
		}
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return errors.New("weightipc: server is closed")
	}
	if s.manifest != nil || s.loading {
		s.mu.Unlock()
		return errors.New("weightipc: checkpoint already loaded")
	}
	s.loading = true
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		s.loading = false
		s.mu.Unlock()
	}()

	sharded, err := safetensors.OpenSharded(dir)
	if err != nil {
		return fmt.Errorf("weightipc: open checkpoint %s: %w", dir, err)
	}
	defer sharded.Close()

	entries, dataBytes, err := planLayout(sharded, s.cfg.AlignBytes, filterGlob)
	if err != nil {
		return err
	}

	uuid, err := s.drv.DeviceUUID(s.cfg.DeviceOrdinal)
	if err != nil {
		return fmt.Errorf("weightipc: device %d uuid: %w", s.cfg.DeviceOrdinal, err)
	}

	var (
		slabPtr     DevicePtr
		slabBytes   int64
		granularity int64
		vmmHandle   uint64
		exportFD    = -1
		ipcB64      string
	)
	cleanupAlloc := func() {
		if exportFD >= 0 {
			_ = unix.Close(exportFD)
		}
		if s.cfg.Mode == ModeIPC {
			if slabPtr != 0 {
				_ = s.drv.FreeIPC(slabPtr)
			}
		} else {
			if slabPtr != 0 {
				_ = s.drv.UnmapVMM(slabPtr, slabBytes)
			}
			if vmmHandle != 0 {
				_ = s.drv.ReleaseVMM(vmmHandle)
			}
		}
	}

	switch s.cfg.Mode {
	case ModeVMM:
		gran, err := s.drv.VMMGranularity(s.cfg.DeviceOrdinal)
		if err != nil {
			return err
		}
		granularity = gran
		slabBytes, err = RoundUp(dataBytes, gran)
		if err != nil {
			return err
		}
		vmmHandle, exportFD, slabPtr, err = s.drv.CreateVMM(s.cfg.DeviceOrdinal, slabBytes)
		if err != nil {
			return err
		}
	case ModeIPC:
		var h IPCHandle
		slabPtr, slabBytes, h, err = s.drv.AllocIPC(s.cfg.DeviceOrdinal, dataBytes)
		if err != nil {
			return err
		}
		ipcB64 = h.Base64()
	}

	slabSHA, err := loadAndHashSlab(dir, sharded, entries, dataBytes, slabPtr, s.drv)
	if err != nil {
		cleanupAlloc()
		return err
	}

	modelID := s.cfg.ModelID
	if modelID == "" {
		modelID = filepath.Base(filepath.Clean(dir))
	}

	slabDesc := SlabDesc{
		Index:        0,
		Mode:         s.cfg.Mode,
		Access:       s.cfg.Access,
		SlabBytes:    slabBytes,
		DataBytes:    dataBytes,
		Granularity:  granularity,
		SlabSHA256:   slabSHA,
		IPCHandleB64: ipcB64,
		FDIndex:      0,
	}
	manifest := &StateManifest{
		Version:       ProtocolVersion,
		ModelID:       modelID,
		DeviceUUID:    uuid,
		DeviceOrdinal: s.cfg.DeviceOrdinal,
		Mode:          s.cfg.Mode,
		Access:        s.cfg.Access,
		SlabBytes:     slabBytes,
		DataBytes:     dataBytes,
		SlabSHA256:    slabSHA,
		AlignBytes:    s.cfg.AlignBytes,
		IPCHandleB64:  ipcB64,
		Slabs:         []SlabDesc{slabDesc},
		Tensors:       entries,
	}
	if err := manifest.Validate(); err != nil {
		cleanupAlloc()
		return err
	}
	rawJSON, err := json.Marshal(manifest)
	if err != nil {
		cleanupAlloc()
		return fmt.Errorf("weightipc: marshal manifest: %w", err)
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		cleanupAlloc()
		return errors.New("weightipc: server closed during load")
	}
	s.manifest = manifest
	s.manifestJSON = rawJSON
	s.slabPtr = slabPtr
	s.vmmHandle = vmmHandle
	s.exportFD = exportFD
	s.mu.Unlock()
	return nil
}

func planLayout(sharded *safetensors.Sharded, align int64, filterGlob string) ([]TensorDesc, int64, error) {
	names := make([]string, 0, len(sharded.Shard))
	for name := range sharded.Shard {
		if filterGlob != "" {
			matched, err := filepath.Match(filterGlob, name)
			if err != nil {
				return nil, 0, fmt.Errorf("weightipc: filter %q: %w", filterGlob, err)
			}
			if !matched {
				continue
			}
		}
		names = append(names, name)
	}
	slices.SortFunc(names, cmp.Compare)

	entries := make([]TensorDesc, 0, len(names))
	var offset int64
	for _, name := range names {
		info, ok := sharded.Info(name)
		if !ok {
			return nil, 0, fmt.Errorf("weightipc: missing tensor info %q", name)
		}
		alignedOff, err := RoundUp(offset, align)
		if err != nil {
			return nil, 0, err
		}
		if info.Size < 0 || alignedOff > math.MaxInt64-info.Size {
			return nil, 0, fmt.Errorf("weightipc: tensor %q size %d overflows offset", name, info.Size)
		}
		entries = append(entries, TensorDesc{
			Name:      name,
			Dtype:     string(info.Dtype),
			Shape:     slices.Clone(info.Shape),
			SlabIndex: 0,
			Offset:    alignedOff,
			NBytes:    info.Size,
		})
		offset = alignedOff + info.Size
	}
	total, err := RoundUp(offset, align)
	if err != nil {
		return nil, 0, err
	}
	if total == 0 {
		if filterGlob != "" {
			return nil, 0, fmt.Errorf("weightipc: no tensors matched filter %q", filterGlob)
		}
		return nil, 0, errors.New("weightipc: checkpoint contains no tensor bytes")
	}
	return entries, total, nil
}

// loadAndHashSlab copies tensors into slabPtr in offset order, zero-filling
// alignment gaps so the slab SHA-256 over [0, dataBytes) is deterministic.
func loadAndHashSlab(
	modelDir string,
	sharded *safetensors.Sharded,
	entries []TensorDesc,
	dataBytes int64,
	slabPtr DevicePtr,
	drv Driver,
) (string, error) {
	slabHasher := sha256.New()
	var cursor int64
	zeroBuf := make([]byte, 4096)

	writeZeros := func(count int64) error {
		for count > 0 {
			n := min(int64(len(zeroBuf)), count)
			if err := drv.CopyHtoD(slabPtr+DevicePtr(cursor), zeroBuf[:n]); err != nil {
				return err
			}
			_, _ = slabHasher.Write(zeroBuf[:n])
			cursor += n
			count -= n
		}
		return nil
	}

	mappedShards := make(map[string]*safetensors.Mapped)
	defer func() {
		for _, m := range mappedShards {
			_ = m.Close()
		}
	}()
	streamBuf := make([]byte, copyChunkBytes)

	for i := range entries {
		e := &entries[i]
		if e.Offset > cursor {
			if err := writeZeros(e.Offset - cursor); err != nil {
				return "", fmt.Errorf("weightipc: zero gap before %q: %w", e.Name, err)
			}
		}
		tensorHasher := sha256.New()
		shard := sharded.Shard[e.Name]
		mapped, ok := mappedShards[shard]
		if !ok {
			if m, err := safetensors.Map(filepath.Join(modelDir, shard)); err == nil {
				mapped = m
				mappedShards[shard] = m
			} else {
				mappedShards[shard] = nil
			}
		}

		if mapped != nil {
			raw, err := mapped.TensorBytes(e.Name)
			if err != nil {
				return "", fmt.Errorf("weightipc: read mapped tensor %q: %w", e.Name, err)
			}
			if int64(len(raw)) != e.NBytes {
				return "", fmt.Errorf("weightipc: tensor %q byte size %d != planned %d", e.Name, len(raw), e.NBytes)
			}
			for off := 0; off < len(raw); off += copyChunkBytes {
				end := min(off+copyChunkBytes, len(raw))
				chunk := raw[off:end]
				if err := drv.CopyHtoD(slabPtr+DevicePtr(e.Offset+int64(off)), chunk); err != nil {
					return "", fmt.Errorf("weightipc: copy tensor %q: %w", e.Name, err)
				}
				_, _ = tensorHasher.Write(chunk)
				_, _ = slabHasher.Write(chunk)
			}
		} else {
			r, err := sharded.TensorReader(e.Name)
			if err != nil {
				return "", fmt.Errorf("weightipc: open tensor reader %q: %w", e.Name, err)
			}
			var written int64
			for written < e.NBytes {
				n := min(int64(len(streamBuf)), e.NBytes-written)
				if _, err := io.ReadFull(r, streamBuf[:n]); err != nil {
					return "", fmt.Errorf("weightipc: read tensor %q: %w", e.Name, err)
				}
				chunk := streamBuf[:n]
				if err := drv.CopyHtoD(slabPtr+DevicePtr(e.Offset+written), chunk); err != nil {
					return "", fmt.Errorf("weightipc: copy tensor %q: %w", e.Name, err)
				}
				_, _ = tensorHasher.Write(chunk)
				_, _ = slabHasher.Write(chunk)
				written += n
			}
		}
		e.SHA256 = hex.EncodeToString(tensorHasher.Sum(nil))
		cursor = e.Offset + e.NBytes
	}

	if dataBytes > cursor {
		if err := writeZeros(dataBytes - cursor); err != nil {
			return "", fmt.Errorf("weightipc: zero trailing slab padding: %w", err)
		}
	}
	return hex.EncodeToString(slabHasher.Sum(nil)), nil
}

// WriteManifest writes the loaded StateManifest atomically to path with mode 0600.
func (s *Server) WriteManifest(path string) error {
	s.mu.Lock()
	m := s.manifest
	s.mu.Unlock()
	if m == nil {
		return errors.New("weightipc: no checkpoint loaded")
	}
	return WriteManifest(path, m)
}

// ServeUnix creates a 0600 AF_UNIX socket at sockPath and serves fetch_state_json
// requests until [Server.Close] is called.
func (s *Server) ServeUnix(sockPath string) error {
	if sockPath == "" {
		return errors.New("weightipc: socket path is required")
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return errors.New("weightipc: server is closed")
	}
	if s.manifest == nil {
		s.mu.Unlock()
		return errors.New("weightipc: LoadSafetensors must be called before ServeUnix")
	}
	if s.listener != nil {
		s.mu.Unlock()
		return errors.New("weightipc: server already listening")
	}
	s.mu.Unlock()

	if err := os.MkdirAll(filepath.Dir(sockPath), 0o755); err != nil {
		return fmt.Errorf("weightipc: mkdir socket dir: %w", err)
	}
	_ = os.Remove(sockPath)
	addr, err := net.ResolveUnixAddr("unix", sockPath)
	if err != nil {
		return fmt.Errorf("weightipc: resolve unix addr %s: %w", sockPath, err)
	}
	ln, err := net.ListenUnix("unix", addr)
	if err != nil {
		return fmt.Errorf("weightipc: listen %s: %w", sockPath, err)
	}
	if err := os.Chmod(sockPath, 0o600); err != nil {
		_ = ln.Close()
		_ = os.Remove(sockPath)
		return fmt.Errorf("weightipc: chmod socket %s: %w", sockPath, err)
	}

	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		_ = ln.Close()
		_ = os.Remove(sockPath)
		return nil
	}
	s.listener = ln
	s.socketPath = sockPath
	s.mu.Unlock()
	s.readyOnce.Do(func() { close(s.readyCh) })

	for {
		conn, err := ln.AcceptUnix()
		if err != nil {
			s.mu.Lock()
			closed := s.closed
			s.mu.Unlock()
			if closed || errors.Is(err, net.ErrClosed) {
				return nil
			}
			return fmt.Errorf("weightipc: accept %s: %w", sockPath, err)
		}
		s.mu.Lock()
		if s.closed {
			s.mu.Unlock()
			conn.Close()
			return nil
		}
		s.wg.Add(1)
		s.mu.Unlock()
		go s.handleConn(conn)
	}
}

func (s *Server) handleConn(conn *net.UnixConn) {
	defer s.wg.Done()
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(15 * time.Second))

	if len(s.cfg.AllowedUIDs) > 0 {
		uid, err := peerUID(conn)
		if err != nil || !slices.Contains(s.cfg.AllowedUIDs, uid) {
			return
		}
	}
	if err := readFetchRequest(conn); err != nil {
		return
	}

	s.mu.Lock()
	payload := s.manifestJSON
	var fds []int
	if s.manifest != nil && s.manifest.Mode == ModeVMM && s.exportFD >= 0 {
		fds = []int{s.exportFD}
	}
	s.mu.Unlock()

	if len(payload) == 0 {
		return
	}
	_ = sendStateResponse(conn, payload, fds)
}

// Close shuts down the listener, removes the socket file, closes exported file
// descriptors, and releases the GPU slab. Close is safe to call multiple times.
func (s *Server) Close() error {
	var closeErr error
	s.closeOnce.Do(func() {
		s.mu.Lock()
		s.closed = true
		ln := s.listener
		s.listener = nil
		sockPath := s.socketPath
		s.socketPath = ""
		s.mu.Unlock()

		var errs []error
		if ln != nil {
			if err := ln.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
				errs = append(errs, err)
			}
		}
		s.wg.Wait()

		if sockPath != "" {
			if err := os.Remove(sockPath); err != nil && !os.IsNotExist(err) {
				errs = append(errs, err)
			}
		}

		s.mu.Lock()
		exportFD := s.exportFD
		s.exportFD = -1
		slabPtr := s.slabPtr
		s.slabPtr = 0
		vmmHandle := s.vmmHandle
		s.vmmHandle = 0
		manifest := s.manifest
		s.mu.Unlock()

		if exportFD >= 0 {
			errs = append(errs, unix.Close(exportFD))
		}
		if manifest != nil && manifest.Mode == ModeIPC {
			if slabPtr != 0 {
				errs = append(errs, s.drv.FreeIPC(slabPtr))
			}
		} else {
			if slabPtr != 0 && manifest != nil {
				errs = append(errs, s.drv.UnmapVMM(slabPtr, manifest.SlabBytes))
			}
			if vmmHandle != 0 {
				errs = append(errs, s.drv.ReleaseVMM(vmmHandle))
			}
		}
		closeErr = errors.Join(errs...)
	})
	return closeErr
}
