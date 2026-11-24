//go:build !windows

package weightipc_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"golang.org/x/sys/unix"

	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// fakeDriver simulates CUDA VMM and IPC allocations in host memory so every
// code path in weightipc runs GPU-free on macOS and Linux.
type fakeDriver struct {
	mu          sync.Mutex
	granularity int64
	uuids       map[int]string

	nextHandle uint64
	nextPtr    weightipc.DevicePtr

	// Backing memory for physical allocations (keyed by handle or IPC handle).
	vmmBacking map[uint64][]byte
	vmmByFDIno map[uint64]uint64 // fstat ino -> vmmHandle
	ipcBacking map[weightipc.IPCHandle][]byte

	// Active virtual mappings: basePtr -> fakeMapping
	mappings map[weightipc.DevicePtr]*fakeMapping

	// Telemetry counters for assertions.
	importVMMCalls atomic.Int64
	unmapVMMCalls  atomic.Int64
	openIPCCalls   atomic.Int64
	closeIPCCalls  atomic.Int64
	lastImportAcc  weightipc.Access
}

type fakeMapping struct {
	data   []byte
	access weightipc.Access
	device int
}

func newFakeDriver() *fakeDriver {
	return &fakeDriver{
		granularity: 4096,
		uuids: map[int]string{
			0: "GPU-11111111-2222-3333-4444-555555555555",
			1: "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
		},
		nextHandle: 1,
		nextPtr:    0x10000000,
		vmmBacking: make(map[uint64][]byte),
		vmmByFDIno: make(map[uint64]uint64),
		ipcBacking: make(map[weightipc.IPCHandle][]byte),
		mappings:   make(map[weightipc.DevicePtr]*fakeMapping),
	}
}

func (f *fakeDriver) DeviceUUID(device int) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if u, ok := f.uuids[device]; ok {
		return u, nil
	}
	return fmt.Sprintf("GPU-00000000-0000-0000-0000-%012d", device), nil
}

func (f *fakeDriver) VMMGranularity(int) (int64, error) {
	return f.granularity, nil
}

func (f *fakeDriver) CreateVMM(device int, size int64) (uint64, int, weightipc.DevicePtr, error) {
	// Create a real OS file descriptor (pipe read end, or temp file) so
	// SCM_RIGHTS can pass it over AF_UNIX and unix.Fstat works on it.
	tmp, err := os.CreateTemp("", "weightipc-fake-vmm-*")
	if err != nil {
		return 0, -1, 0, err
	}
	path := tmp.Name()
	fd, err := unix.Dup(int(tmp.Fd()))
	_ = tmp.Close()
	_ = os.Remove(path)
	if err != nil {
		return 0, -1, 0, err
	}
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		_ = unix.Close(fd)
		return 0, -1, 0, err
	}

	f.mu.Lock()
	defer f.mu.Unlock()
	h := f.nextHandle
	f.nextHandle++
	buf := make([]byte, size)
	f.vmmBacking[h] = buf
	f.vmmByFDIno[st.Ino] = h

	ptr := f.nextPtr
	f.nextPtr += weightipc.DevicePtr(size + 0x10000)
	f.mappings[ptr] = &fakeMapping{data: buf, access: weightipc.AccessReadWrite, device: device}
	return h, fd, ptr, nil
}

func (f *fakeDriver) ImportVMM(device int, fd int, size int64, access weightipc.Access) (weightipc.DevicePtr, error) {
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		return 0, err
	}
	f.importVMMCalls.Add(1)

	f.mu.Lock()
	defer f.mu.Unlock()
	f.lastImportAcc = access
	h, ok := f.vmmByFDIno[st.Ino]
	if !ok {
		return 0, fmt.Errorf("fakeDriver: unknown vmm fd ino %d", st.Ino)
	}
	buf := f.vmmBacking[h]
	if int64(len(buf)) < size {
		return 0, fmt.Errorf("fakeDriver: backing size %d < %d", len(buf), size)
	}
	ptr := f.nextPtr
	f.nextPtr += weightipc.DevicePtr(size + 0x10000)
	f.mappings[ptr] = &fakeMapping{data: buf, access: access, device: device}
	return ptr, nil
}

func (f *fakeDriver) UnmapVMM(ptr weightipc.DevicePtr, size int64) error {
	f.unmapVMMCalls.Add(1)
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.mappings, ptr)
	return nil
}

func (f *fakeDriver) ReleaseVMM(handle uint64) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.vmmBacking, handle)
	return nil
}

func (f *fakeDriver) AllocIPC(device int, size int64) (weightipc.DevicePtr, int64, weightipc.IPCHandle, error) {
	aligned, err := weightipc.RoundUp(size, 4096)
	if err != nil {
		return 0, 0, weightipc.IPCHandle{}, err
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	hID := f.nextHandle
	f.nextHandle++
	var h weightipc.IPCHandle
	binary.LittleEndian.PutUint64(h[:8], hID)
	buf := make([]byte, aligned)
	f.ipcBacking[h] = buf
	ptr := f.nextPtr
	f.nextPtr += weightipc.DevicePtr(aligned + 0x10000)
	f.mappings[ptr] = &fakeMapping{data: buf, access: weightipc.AccessReadWrite, device: device}
	return ptr, aligned, h, nil
}

func (f *fakeDriver) FreeIPC(ptr weightipc.DevicePtr) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.mappings, ptr)
	return nil
}

func (f *fakeDriver) OpenIPC(device int, handle weightipc.IPCHandle) (weightipc.DevicePtr, error) {
	f.openIPCCalls.Add(1)
	f.mu.Lock()
	defer f.mu.Unlock()
	buf, ok := f.ipcBacking[handle]
	if !ok {
		return 0, errors.New("fakeDriver: unknown ipc handle")
	}
	ptr := f.nextPtr
	f.nextPtr += weightipc.DevicePtr(int64(len(buf)) + 0x10000)
	f.mappings[ptr] = &fakeMapping{data: buf, access: weightipc.AccessReadWrite, device: device}
	return ptr, nil
}

func (f *fakeDriver) CloseIPC(ptr weightipc.DevicePtr) error {
	f.closeIPCCalls.Add(1)
	f.mu.Lock()
	defer f.mu.Unlock()
	delete(f.mappings, ptr)
	return nil
}

func (f *fakeDriver) findMappingLocked(ptr weightipc.DevicePtr, n int) (*fakeMapping, int, error) {
	for base, m := range f.mappings {
		if ptr >= base && int(ptr-base)+n <= len(m.data) {
			return m, int(ptr - base), nil
		}
	}
	return nil, 0, fmt.Errorf("fakeDriver: pointer %#x (+%d) not mapped", ptr, n)
}

func (f *fakeDriver) CopyHtoD(dst weightipc.DevicePtr, src []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	m, off, err := f.findMappingLocked(dst, len(src))
	if err != nil {
		return err
	}
	if m.access != weightipc.AccessReadWrite {
		return errors.New("fakeDriver: write fault on PROT_READ mapping")
	}
	copy(m.data[off:off+len(src)], src)
	return nil
}

func (f *fakeDriver) CopyDtoH(dst []byte, src weightipc.DevicePtr) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	m, off, err := f.findMappingLocked(src, len(dst))
	if err != nil {
		return err
	}
	copy(dst, m.data[off:off+len(dst)])
	return nil
}

func (f *fakeDriver) lastImportAccess() weightipc.Access {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.lastImportAcc
}

func writeTestCheckpoint(t *testing.T, tensors []safetensors.Tensor) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "model.safetensors")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, tensors, nil); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return dir
}

func makeTensor(name string, nFloats int, seed byte) safetensors.Tensor {
	data := make([]byte, nFloats*4)
	for i := range data {
		data[i] = byte((int(seed) + i*7) & 0xff)
	}
	return safetensors.Tensor{
		Name:  name,
		Dtype: safetensors.F32,
		Shape: []int{nFloats},
		Data:  data,
	}
}

func shortSockPath(t *testing.T) string {
	t.Helper()
	// Use a short directory under os.TempDir() so AF_UNIX path stays < 104 bytes on macOS.
	dir, err := os.MkdirTemp("", "wipc-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return filepath.Join(dir, "w.sock")
}

func TestVMMUnixEndToEndAndPerms(t *testing.T) {
	drv := newFakeDriver()
	t1 := makeTensor("model.layers.0.attn.q_proj.weight", 64, 1)
	t2 := makeTensor("model.layers.0.mlp.down_proj.weight", 33, 2)
	t3 := makeTensor("model.layers.1.attn.q_proj.weight", 16, 3)
	dir := writeTestCheckpoint(t, []safetensors.Tensor{t1, t2, t3})

	srv, err := weightipc.NewServer(weightipc.ServerConfig{
		Driver:        drv,
		DeviceOrdinal: 0,
		Mode:          weightipc.ModeVMM,
		ModelID:       "test-vmm-model",
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	if err := srv.LoadSafetensors(dir, "model.layers.0.*"); err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}

	sock := shortSockPath(t)
	serveErr := make(chan error, 1)
	go func() { serveErr <- srv.ServeUnix(sock) }()
	<-srv.Ready()

	// Verify 0600 socket permissions.
	fi, err := os.Stat(sock)
	if err != nil {
		t.Fatalf("stat socket: %v", err)
	}
	if perm := fi.Mode().Perm(); perm != 0o600 {
		t.Fatalf("socket perm = %#o, want 0600", perm)
	}

	client, err := weightipc.Open(weightipc.WithDriver(drv), weightipc.WithDevice(0))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer client.Close()

	att, err := client.Attach(sock)
	if err != nil {
		t.Fatalf("Attach: %v", err)
	}
	defer att.Close()

	// Verify PROT_READ enforcement on the fake driver.
	if got := drv.lastImportAccess(); got != weightipc.AccessReadOnly {
		t.Fatalf("ImportVMM access = %q, want %q", got, weightipc.AccessReadOnly)
	}
	if drv.importVMMCalls.Load() != 1 {
		t.Fatalf("importVMMCalls = %d, want 1", drv.importVMMCalls.Load())
	}

	// Verify filtered tensors are present and exact bytes match; layer 1 is excluded.
	for _, want := range []safetensors.Tensor{t1, t2} {
		view, err := client.Tensor(want.Name)
		if err != nil {
			t.Fatalf("client.Tensor(%q): %v", want.Name, err)
		}
		if view.Desc.Offset%weightipc.DefaultAlign != 0 {
			t.Fatalf("tensor %q offset %d not aligned to %d", want.Name, view.Desc.Offset, weightipc.DefaultAlign)
		}
		got, err := att.ReadBytes(want.Name)
		if err != nil {
			t.Fatalf("ReadBytes(%q): %v", want.Name, err)
		}
		if !bytes.Equal(got, want.Data) {
			t.Fatalf("tensor %q bytes mismatch", want.Name)
		}
		// Writing to a PROT_READ mapping must fail on the fake driver.
		if err := drv.CopyHtoD(view.Ptr, []byte{1, 2, 3, 4}); err == nil {
			t.Fatalf("expected write fault on PROT_READ tensor %q", want.Name)
		}
	}
	if _, err := client.Tensor(t3.Name); err == nil {
		t.Fatalf("filtered-out tensor %q should not be present", t3.Name)
	}

	if err := srv.Close(); err != nil {
		t.Fatalf("srv.Close: %v", err)
	}
	if err := <-serveErr; err != nil {
		t.Fatalf("ServeUnix returned error: %v", err)
	}
}

func TestIPCDeduplicatedOpenAcrossManyTensors(t *testing.T) {
	drv := newFakeDriver()
	const numTensors = 256
	tensors := make([]safetensors.Tensor, numTensors)
	for i := range tensors {
		tensors[i] = makeTensor(fmt.Sprintf("model.layers.%03d.weight", i), 8, byte(i))
	}
	dir := writeTestCheckpoint(t, tensors)

	srv, err := weightipc.NewServer(weightipc.ServerConfig{
		Driver:        drv,
		DeviceOrdinal: 0,
		Mode:          weightipc.ModeIPC,
		ModelID:       "many-tensors",
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()

	if err := srv.LoadSafetensors(dir, ""); err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	manifestPath := filepath.Join(t.TempDir(), "manifest.json")
	if err := srv.WriteManifest(manifestPath); err != nil {
		t.Fatalf("WriteManifest: %v", err)
	}

	client, err := weightipc.Open(weightipc.WithDriver(drv))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer client.Close()

	att1, err := client.Attach(manifestPath)
	if err != nil {
		t.Fatalf("Attach #1: %v", err)
	}
	att2, err := client.Attach(manifestPath)
	if err != nil {
		t.Fatalf("Attach #2: %v", err)
	}

	// Across 256 tensors and 2 attachments, OpenIPC must be called exactly ONCE.
	if got := drv.openIPCCalls.Load(); got != 1 {
		t.Fatalf("openIPCCalls = %d, want 1", got)
	}
	for _, want := range tensors[:10] {
		got, err := att1.ReadBytes(want.Name)
		if err != nil {
			t.Fatalf("ReadBytes(%q): %v", want.Name, err)
		}
		if !bytes.Equal(got, want.Data) {
			t.Fatalf("tensor %q bytes mismatch", want.Name)
		}
	}

	// Closing att1 decrements refcount to 1: must NOT call CloseIPC yet.
	if err := att1.Close(); err != nil {
		t.Fatalf("att1.Close: %v", err)
	}
	if got := drv.closeIPCCalls.Load(); got != 0 {
		t.Fatalf("closeIPCCalls after first close = %d, want 0", got)
	}

	// Closing att2 decrements refcount to 0: must call CloseIPC once.
	if err := att2.Close(); err != nil {
		t.Fatalf("att2.Close: %v", err)
	}
	if got := drv.closeIPCCalls.Load(); got != 1 {
		t.Fatalf("closeIPCCalls after second close = %d, want 1", got)
	}
}

func TestVMMProtReadEnforcedEvenWhenManifestRequestsRW(t *testing.T) {
	drv := newFakeDriver()
	dir := writeTestCheckpoint(t, []safetensors.Tensor{makeTensor("w", 16, 9)})

	srv, err := weightipc.NewServer(weightipc.ServerConfig{
		Driver:        drv,
		DeviceOrdinal: 0,
		Mode:          weightipc.ModeVMM,
		Access:        weightipc.AccessReadWrite,
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()
	if err := srv.LoadSafetensors(dir, ""); err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}
	sock := shortSockPath(t)
	go srv.ServeUnix(sock)
	<-srv.Ready()

	// Default client (allowRW=false) must force PROT_READ.
	cRO, err := weightipc.Open(weightipc.WithDriver(drv))
	if err != nil {
		t.Fatal(err)
	}
	defer cRO.Close()
	attRO, err := cRO.Attach(sock)
	if err != nil {
		t.Fatalf("Attach (default RO): %v", err)
	}
	defer attRO.Close()
	if got := drv.lastImportAccess(); got != weightipc.AccessReadOnly {
		t.Fatalf("default client mapped %q, want %q", got, weightipc.AccessReadOnly)
	}

	// Opt-in client (WithAllowReadWrite(true)) may map PROT_READWRITE.
	cRW, err := weightipc.Open(weightipc.WithDriver(drv), weightipc.WithAllowReadWrite(true))
	if err != nil {
		t.Fatal(err)
	}
	defer cRW.Close()
	attRW, err := cRW.Attach(sock)
	if err != nil {
		t.Fatalf("Attach (opt-in RW): %v", err)
	}
	defer attRW.Close()
	if got := drv.lastImportAccess(); got != weightipc.AccessReadWrite {
		t.Fatalf("opt-in RW client mapped %q, want %q", got, weightipc.AccessReadWrite)
	}
}

func TestFailClosedValidation(t *testing.T) {
	drv := newFakeDriver()
	ptr, aligned, ipcHandle, err := drv.AllocIPC(0, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer drv.FreeIPC(ptr)
	payload := bytes.Repeat([]byte{0xab}, 64)
	if err := drv.CopyHtoD(ptr, payload); err != nil {
		t.Fatal(err)
	}
	goodTensorSum := sha256.Sum256(payload)
	goodTensorSHA := hex.EncodeToString(goodTensorSum[:])

	baseManifest := func() *weightipc.StateManifest {
		return &weightipc.StateManifest{
			Version:       weightipc.ProtocolVersion,
			ModelID:       "neg-test",
			DeviceUUID:    "GPU-11111111-2222-3333-4444-555555555555",
			DeviceOrdinal: 0,
			Mode:          weightipc.ModeIPC,
			Access:        weightipc.AccessReadOnly,
			SlabBytes:     aligned,
			DataBytes:     256,
			AlignBytes:    weightipc.DefaultAlign,
			IPCHandleB64:  ipcHandle.Base64(),
			Tensors: []weightipc.TensorDesc{
				{
					Name:      "t0",
					Dtype:     "F32",
					Shape:     []int{16},
					SlabIndex: 0,
					Offset:    0,
					NBytes:    64,
					SHA256:    goodTensorSHA,
				},
			},
		}
	}

	cases := []struct {
		name    string
		mutate  func(*weightipc.StateManifest)
		opts    []weightipc.ClientOption
		wantErr string
	}{
		{
			name: "out_of_bounds_offset",
			mutate: func(m *weightipc.StateManifest) {
				m.Tensors[0].Offset = aligned
				m.Tensors[0].NBytes = 64
			},
			wantErr: "exceeds slab",
		},
		{
			name: "negative_offset",
			mutate: func(m *weightipc.StateManifest) {
				m.Tensors[0].Offset = -256
			},
			wantErr: "negative offset",
		},
		{
			name: "misaligned_offset",
			mutate: func(m *weightipc.StateManifest) {
				m.Tensors[0].Offset = 128
			},
			wantErr: "not aligned",
		},
		{
			name: "overlapping_writable_regions",
			mutate: func(m *weightipc.StateManifest) {
				m.Access = weightipc.AccessReadWrite
				m.Tensors[0].NBytes = 512
				m.Tensors = append(m.Tensors, weightipc.TensorDesc{
					Name:      "t1",
					Dtype:     "F32",
					Shape:     []int{16},
					SlabIndex: 0,
					Offset:    256,
					NBytes:    64,
				})
			},
			wantErr: "overlapping tensors",
		},
		{
			name: "device_ordinal_mismatch",
			mutate: func(m *weightipc.StateManifest) {
				m.DeviceOrdinal = 1
				m.DeviceUUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
			},
			opts:    []weightipc.ClientOption{weightipc.WithDevice(0)},
			wantErr: "manifest device 1 != client device 0",
		},
		{
			name: "device_uuid_mismatch",
			mutate: func(m *weightipc.StateManifest) {
				m.DeviceUUID = "GPU-ffffffff-ffff-ffff-ffff-ffffffffffff"
			},
			wantErr: "device_uuid",
		},
		{
			name: "slab_sha256_mismatch",
			mutate: func(m *weightipc.StateManifest) {
				m.SlabSHA256 = strings.Repeat("0", 64)
			},
			wantErr: "slab 0 sha256 mismatch",
		},
		{
			name: "tensor_sha256_mismatch",
			mutate: func(m *weightipc.StateManifest) {
				m.Tensors[0].SHA256 = strings.Repeat("f", 64)
			},
			wantErr: "tensor \"t0\" sha256 mismatch",
		},
		{
			name: "bad_version",
			mutate: func(m *weightipc.StateManifest) {
				m.Version = "weightipc/v999"
			},
			wantErr: "unsupported version",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := baseManifest()
			tc.mutate(m)
			opts := append([]weightipc.ClientOption{weightipc.WithDriver(drv)}, tc.opts...)
			c, err := weightipc.Open(opts...)
			if err != nil {
				t.Fatalf("Open: %v", err)
			}
			defer c.Close()

			att, err := c.AttachManifest(m, nil)
			if err == nil {
				_ = att.Close()
				t.Fatalf("AttachManifest succeeded, want error containing %q", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("AttachManifest error = %q, want substring %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestMalformedFetchStateJSON(t *testing.T) {
	drv := newFakeDriver()
	sock := shortSockPath(t)
	ln, err := net.ListenUnix("unix", &net.UnixAddr{Name: sock, Net: "unix"})
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	go func() {
		conn, err := ln.AcceptUnix()
		if err != nil {
			return
		}
		defer conn.Close()
		buf := make([]byte, 64)
		_, _ = conn.Read(buf)
		bad := []byte("{not valid json")
		var hdr [4]byte
		binary.LittleEndian.PutUint32(hdr[:], uint32(len(bad)))
		_, _ = conn.Write(hdr[:])
		_, _ = conn.Write(bad)
	}()

	c, err := weightipc.Open(weightipc.WithDriver(drv))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	if _, err := c.Attach(sock); err == nil {
		t.Fatal("Attach succeeded on malformed fetch_state_json, want error")
	}
}

func TestPeerUIDRejection(t *testing.T) {
	drv := newFakeDriver()
	dir := writeTestCheckpoint(t, []safetensors.Tensor{makeTensor("w", 8, 1)})

	// Allow only an impossible UID so the current process is rejected.
	srv, err := weightipc.NewServer(weightipc.ServerConfig{
		Driver:        drv,
		DeviceOrdinal: 0,
		Mode:          weightipc.ModeVMM,
		AllowedUIDs:   []uint32{uint32(os.Getuid()) + 99999},
	})
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()
	if err := srv.LoadSafetensors(dir, ""); err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}

	sock := shortSockPath(t)
	go srv.ServeUnix(sock)
	<-srv.Ready()

	c, err := weightipc.Open(weightipc.WithDriver(drv))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	if _, err := c.Attach(sock); err == nil {
		t.Fatal("Attach succeeded despite disallowed peer UID, want error")
	}
}

func TestConcurrentAttachDetachRace(t *testing.T) {
	drv := newFakeDriver()
	t1 := makeTensor("a.weight", 32, 11)
	t2 := makeTensor("b.weight", 48, 22)
	dir := writeTestCheckpoint(t, []safetensors.Tensor{t1, t2})

	srv, err := weightipc.NewServer(weightipc.ServerConfig{
		Driver:        drv,
		DeviceOrdinal: 0,
		Mode:          weightipc.ModeVMM,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	if err := srv.LoadSafetensors(dir, ""); err != nil {
		t.Fatal(err)
	}
	sock := shortSockPath(t)
	go srv.ServeUnix(sock)
	<-srv.Ready()

	client, err := weightipc.Open(weightipc.WithDriver(drv))
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	const workers = 16
	const iters = 5
	var wg sync.WaitGroup
	errCh := make(chan error, workers*iters)

	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range iters {
				att, err := client.Attach(sock)
				if err != nil {
					errCh <- err
					return
				}
				got, err := att.ReadBytes("a.weight")
				if err != nil {
					_ = att.Close()
					errCh <- err
					return
				}
				if !bytes.Equal(got, t1.Data) {
					_ = att.Close()
					errCh <- errors.New("concurrent tensor data mismatch")
					return
				}
				if _, err := client.Tensor("b.weight"); err != nil {
					_ = att.Close()
					errCh <- err
					return
				}
				if err := att.Close(); err != nil {
					errCh <- err
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent attach/detach error: %v", err)
	}
	if err := client.Close(); err != nil {
		t.Fatalf("client.Close: %v", err)
	}
	// Every ImportVMM must be balanced by an UnmapVMM once all attachments close.
	if imports, unmaps := drv.importVMMCalls.Load(), drv.unmapVMMCalls.Load(); imports != unmaps {
		t.Fatalf("imbalanced VMM lifecycle: imports=%d unmaps=%d", imports, unmaps)
	}
}

func TestManifestJSONRoundTripSchema(t *testing.T) {
	// Ensure a flat Python-produced fetch_state_json payload (without slabs[])
	// validates cleanly.
	raw := `{
		"version": "weightipc/v1",
		"model_id": "llama-3-8b",
		"device_uuid": "GPU-11111111-2222-3333-4444-555555555555",
		"device_ordinal": 0,
		"mode": "vmm",
		"access": "ro",
		"slab_bytes": 4096,
		"slab_sha256": "` + strings.Repeat("a", 64) + `",
		"tensors": [
			{"name": "embed.weight", "dtype": "BF16", "shape": [4, 4], "slab_index": 0, "offset": 0, "nbytes": 32}
		]
	}`
	var m weightipc.StateManifest
	if err := json.Unmarshal([]byte(raw), &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if err := m.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
}
