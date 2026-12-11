package handoff

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"golang.org/x/sys/unix"
)

// makeDummyPOSIXFD creates a real OS pipe FD that stands in for a CUDA VMM
// POSIX_FD handle in GPU-free tests, registering cleanup on t.
func makeDummyPOSIXFD(t *testing.T) int {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe: %v", err)
	}
	_ = w.Close()
	fd, err := dupCloexec(int(r.Fd()))
	_ = r.Close()
	if err != nil {
		t.Fatalf("dupCloexec: %v", err)
	}
	t.Cleanup(func() { _ = unix.Close(fd) })
	return fd
}

func assertFDClosed(t *testing.T, fd int) {
	t.Helper()
	if _, err := unix.FcntlInt(uintptr(fd), unix.F_GETFD, 0); err == nil {
		t.Errorf("expected fd %d to be closed, but it is still open", fd)
	}
}

func TestInProcessHandoff(t *testing.T) {
	parentVMM := newFakeVMM()
	childVMM := newFakeVMM()

	parent, err := New(Options{RunID: "run-inproc", VMM: parentVMM})
	if err != nil {
		t.Fatalf("New parent: %v", err)
	}
	defer parent.Close()

	ln, err := parent.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("parent Listen: %v", err)
	}
	defer ln.Close()
	addr := ln.Addr().String()

	weightFD := makeDummyPOSIXFD(t)
	kvFD := makeDummyPOSIXFD(t)

	if err := parent.RegisterSlab(SlabSpec{
		Name:          "weights",
		DeviceOrdinal: 0,
		DeviceUUID:    parentVMM.UUIDs[0],
		BaseVA:        0x7000_0000_0000,
		Size:          4 << 20,
		Granularity:   2 << 20,
		Mode:          RequireSameVA,
		Access:        AccessReadOnly,
		SHA256:        "deadbeef",
	}, weightFD); err != nil {
		t.Fatalf("RegisterSlab weights: %v", err)
	}
	if err := parent.RegisterSlab(SlabSpec{
		Name:          "kvcache",
		DeviceOrdinal: 0,
		DeviceUUID:    parentVMM.UUIDs[0],
		BaseVA:        0x7000_1000_0000,
		Size:          8 << 20,
		Granularity:   2 << 20,
		Mode:          AllowRelocate,
		Access:        AccessReadWrite,
	}, kvFD); err != nil {
		t.Fatalf("RegisterSlab kvcache: %v", err)
	}

	parentFD, childFD, err := socketPair()
	if err != nil {
		t.Fatalf("socketPair: %v", err)
	}

	childErrCh := make(chan error, 1)
	var child *Upgrader
	go func() {
		var err error
		child, err = New(Options{
			VMM:               childVMM,
			ControlFD:         childFD,
			ExpectedParentPID: os.Getpid(),
		})
		if err != nil {
			childErrCh <- err
			return
		}
		childLn, err := child.Listen("tcp", addr)
		if err != nil {
			childErrCh <- fmt.Errorf("child Listen: %w", err)
			return
		}
		defer childLn.Close()
		if err := child.Ready(); err != nil {
			childErrCh <- fmt.Errorf("child Ready: %w", err)
			return
		}
		childErrCh <- nil
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := parent.upgradeOverFD(ctx, parentFD); err != nil {
		t.Fatalf("parent upgradeOverFD: %v", err)
	}
	if err := <-childErrCh; err != nil {
		t.Fatalf("child error: %v", err)
	}

	select {
	case <-parent.Exit():
	default:
		t.Fatal("parent Exit() channel was not closed after child Ready")
	}

	if !child.IsChild() || child.GenerationID() != 1 || child.RunID() != "run-inproc" {
		t.Fatalf("child metadata mismatch: isChild=%v gen=%d run=%q",
			child.IsChild(), child.GenerationID(), child.RunID())
	}

	wSlab, ok := child.AdoptedSlab("weights")
	if !ok {
		t.Fatal("missing adopted slab weights")
	}
	if wSlab.BaseVA != 0x7000_0000_0000 || wSlab.Access != AccessReadOnly || wSlab.SHA256 != "deadbeef" {
		t.Fatalf("unexpected weights slab: %+v", wSlab)
	}
	if gotAccess, ok := childVMM.AccessFor(wSlab.BaseVA); !ok || gotAccess != AccessReadOnly {
		t.Fatalf("weights VMM access = %v (ok=%v), want AccessReadOnly", gotAccess, ok)
	}

	kvSlab, ok := child.AdoptedSlab("kvcache")
	if !ok {
		t.Fatal("missing adopted slab kvcache")
	}
	if kvSlab.BaseVA != 0x7000_1000_0000 || kvSlab.Access != AccessReadWrite {
		t.Fatalf("unexpected kvcache slab: %+v", kvSlab)
	}
	if gotAccess, ok := childVMM.AccessFor(kvSlab.BaseVA); !ok || gotAccess != AccessReadWrite {
		t.Fatalf("kvcache VMM access = %v (ok=%v), want AccessReadWrite", gotAccess, ok)
	}

	wAdoptedFD := wSlab.FD
	kvAdoptedFD := kvSlab.FD
	if err := child.Close(); err != nil {
		t.Fatalf("child.Close: %v", err)
	}
	assertFDClosed(t, wAdoptedFD)
	assertFDClosed(t, kvAdoptedFD)
	childVMM.AssertClean(t)
}

func TestRequireSameVACollisionFailsClosed(t *testing.T) {
	for _, tc := range []struct {
		name              string
		returnDifferentVA bool
	}{
		{name: "driver_returns_collision_err", returnDifferentVA: false},
		{name: "driver_returns_different_va", returnDifferentVA: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			parentVMM := newFakeVMM()
			childVMM := newFakeVMM()
			childVMM.ReturnDifferentVA = tc.returnDifferentVA
			// Collide on the SECOND slab so the first slab must be rolled back!
			childVMM.CollideVAs[0x7000_2000_0000] = true

			parent, err := New(Options{RunID: "run-vacollide", VMM: parentVMM})
			if err != nil {
				t.Fatalf("New parent: %v", err)
			}
			defer parent.Close()

			ln, err := parent.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatalf("parent Listen: %v", err)
			}
			defer ln.Close()

			for _, s := range []SlabSpec{
				{
					Name:          "slab0",
					DeviceOrdinal: 0,
					DeviceUUID:    parentVMM.UUIDs[0],
					BaseVA:        0x7000_1000_0000,
					Size:          2 << 20,
					Granularity:   2 << 20,
					Mode:          RequireSameVA,
					Access:        AccessReadOnly,
				},
				{
					Name:          "slab1_collides",
					DeviceOrdinal: 0,
					DeviceUUID:    parentVMM.UUIDs[0],
					BaseVA:        0x7000_2000_0000,
					Size:          2 << 20,
					Granularity:   2 << 20,
					Mode:          RequireSameVA,
					Access:        AccessReadOnly,
				},
			} {
				if err := parent.RegisterSlab(s, makeDummyPOSIXFD(t)); err != nil {
					t.Fatalf("RegisterSlab %s: %v", s.Name, err)
				}
			}

			parentFD, childFD, err := socketPair()
			if err != nil {
				t.Fatalf("socketPair: %v", err)
			}

			childErrCh := make(chan error, 1)
			go func() {
				_, err := New(Options{VMM: childVMM, ControlFD: childFD})
				childErrCh <- err
			}()

			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			upErr := parent.upgradeOverFD(ctx, parentFD)
			childErr := <-childErrCh

			if !errors.Is(childErr, ErrVACollision) {
				t.Fatalf("child err = %v, want ErrVACollision", childErr)
			}
			if upErr == nil {
				t.Fatal("parent upgradeOverFD succeeded, want error")
			}

			// Parent must stay live (Exit not closed).
			select {
			case <-parent.Exit():
				t.Fatal("parent Exit() closed despite failed upgrade")
			default:
			}

			// First slab must have been unmapped and freed; zero VMM leaks.
			childVMM.AssertClean(t)
			if childVMM.totalUnmaps != 1 {
				t.Errorf("totalUnmaps = %d, want 1 (rollback of slab0)", childVMM.totalUnmaps)
			}
		})
	}
}

func TestAllowRelocate(t *testing.T) {
	parentVMM := newFakeVMM()
	childVMM := newFakeVMM()
	childVMM.CollideVAs[0x7000_1000_0000] = true

	parent, err := New(Options{RunID: "run-reloc", VMM: parentVMM})
	if err != nil {
		t.Fatalf("New parent: %v", err)
	}
	defer parent.Close()

	if err := parent.RegisterSlab(SlabSpec{
		Name:          "kv",
		DeviceOrdinal: 0,
		DeviceUUID:    parentVMM.UUIDs[0],
		BaseVA:        0x7000_1000_0000,
		Size:          4 << 20,
		Granularity:   2 << 20,
		Mode:          AllowRelocate,
		Access:        AccessReadWrite,
	}, makeDummyPOSIXFD(t)); err != nil {
		t.Fatalf("RegisterSlab: %v", err)
	}

	parentFD, childFD, err := socketPair()
	if err != nil {
		t.Fatalf("socketPair: %v", err)
	}

	var child *Upgrader
	childErrCh := make(chan error, 1)
	go func() {
		var err error
		child, err = New(Options{VMM: childVMM, ControlFD: childFD})
		if err != nil {
			childErrCh <- err
			return
		}
		childErrCh <- child.Ready()
	}()

	if err := parent.upgradeOverFD(context.Background(), parentFD); err != nil {
		t.Fatalf("upgradeOverFD: %v", err)
	}
	if err := <-childErrCh; err != nil {
		t.Fatalf("child: %v", err)
	}

	slab, ok := child.AdoptedSlab("kv")
	if !ok {
		t.Fatal("missing kv slab")
	}
	if slab.RequestedVA != 0x7000_1000_0000 {
		t.Errorf("RequestedVA = %#x, want 0x700010000000", slab.RequestedVA)
	}
	if slab.BaseVA == slab.RequestedVA || slab.BaseVA == 0 {
		t.Errorf("expected relocated BaseVA != %#x, got %#x", slab.RequestedVA, slab.BaseVA)
	}
	if err := child.Close(); err != nil {
		t.Fatalf("child.Close: %v", err)
	}
	childVMM.AssertClean(t)
}

func TestValidationFailuresFailClosed(t *testing.T) {
	t.Run("device_uuid_mismatch", func(t *testing.T) {
		parentVMM := newFakeVMM()
		childVMM := newFakeVMM()
		childVMM.UUIDs[0] = "GPU-99999999-9999-9999-9999-999999999999"

		parent, err := New(Options{VMM: parentVMM})
		if err != nil {
			t.Fatal(err)
		}
		defer parent.Close()
		if err := parent.RegisterSlab(SlabSpec{
			Name:          "w",
			DeviceOrdinal: 0,
			DeviceUUID:    parentVMM.UUIDs[0],
			BaseVA:        0x7000_1000_0000,
			Size:          2 << 20,
			Granularity:   2 << 20,
		}, makeDummyPOSIXFD(t)); err != nil {
			t.Fatal(err)
		}

		pfd, cfd, err := socketPair()
		if err != nil {
			t.Fatal(err)
		}
		cerr := make(chan error, 1)
		go func() {
			_, err := New(Options{VMM: childVMM, ControlFD: cfd})
			cerr <- err
		}()
		if err := parent.upgradeOverFD(context.Background(), pfd); err == nil {
			t.Fatal("expected parent upgrade error")
		}
		if err := <-cerr; !errors.Is(err, ErrDeviceMismatch) {
			t.Fatalf("child err = %v, want ErrDeviceMismatch", err)
		}
		childVMM.AssertClean(t)
	})

	t.Run("granularity_mismatch", func(t *testing.T) {
		parentVMM := newFakeVMM()
		childVMM := newFakeVMM()
		childVMM.Granularities[0] = 4 << 20 // differs from parent's 2 MiB

		parent, err := New(Options{VMM: parentVMM})
		if err != nil {
			t.Fatal(err)
		}
		defer parent.Close()
		if err := parent.RegisterSlab(SlabSpec{
			Name:          "w",
			DeviceOrdinal: 0,
			DeviceUUID:    parentVMM.UUIDs[0],
			BaseVA:        0x7000_1000_0000,
			Size:          2 << 20,
			Granularity:   2 << 20,
		}, makeDummyPOSIXFD(t)); err != nil {
			t.Fatal(err)
		}

		pfd, cfd, err := socketPair()
		if err != nil {
			t.Fatal(err)
		}
		cerr := make(chan error, 1)
		go func() {
			_, err := New(Options{VMM: childVMM, ControlFD: cfd})
			cerr <- err
		}()
		if err := parent.upgradeOverFD(context.Background(), pfd); err == nil {
			t.Fatal("expected parent upgrade error")
		}
		if err := <-cerr; !errors.Is(err, ErrGranularityMismatch) {
			t.Fatalf("child err = %v, want ErrGranularityMismatch", err)
		}
		childVMM.AssertClean(t)
	})

	t.Run("fd_count_mismatch", func(t *testing.T) {
		pfd, cfd, err := socketPair()
		if err != nil {
			t.Fatal(err)
		}
		uc, err := unixConnFromFD(pfd)
		if err != nil {
			t.Fatal(err)
		}
		defer uc.Close()

		// Manifest declares 1 slab, but send 0 FDs.
		m := Manifest{
			Version:      ManifestVersion,
			RunID:        "r",
			GenerationID: 1,
			ParentPID:    os.Getpid(),
			Slabs: []SlabSpec{{
				Name:          "w",
				DeviceOrdinal: 0,
				BaseVA:        0x7000_1000_0000,
				Size:          2 << 20,
				Granularity:   2 << 20,
			}},
		}
		cerr := make(chan error, 1)
		childVMM := newFakeVMM()
		go func() {
			_, err := New(Options{VMM: childVMM, ControlFD: cfd})
			cerr <- err
		}()
		if err := sendManifestAndFDs(uc, m, nil); err != nil {
			t.Fatalf("sendManifestAndFDs: %v", err)
		}
		if err := <-cerr; !errors.Is(err, ErrFDCountMismatch) {
			t.Fatalf("child err = %v, want ErrFDCountMismatch", err)
		}
		childVMM.AssertClean(t)
	})

	t.Run("corrupt_manifest", func(t *testing.T) {
		pfd, cfd, err := socketPair()
		if err != nil {
			t.Fatal(err)
		}
		uc, err := unixConnFromFD(pfd)
		if err != nil {
			t.Fatal(err)
		}
		defer uc.Close()

		cerr := make(chan error, 1)
		childVMM := newFakeVMM()
		go func() {
			_, err := New(Options{VMM: childVMM, ControlFD: cfd})
			cerr <- err
		}()

		// Write header for 5-byte corrupt JSON + 0 FDs + sentinel.
		corrupt := []byte("{bad!")
		hdr := []byte{0, 0, 0, 5, 0, 0, 0, 0}
		if err := writeFull(uc, append(append(hdr, corrupt...), 0)); err != nil {
			t.Fatal(err)
		}
		if err := <-cerr; !errors.Is(err, ErrInvalidManifest) {
			t.Fatalf("child err = %v, want ErrInvalidManifest", err)
		}
		childVMM.AssertClean(t)
	})
}

func TestListenUnixSecurePermissions(t *testing.T) {
	dir, err := os.MkdirTemp("/tmp", "handoff-")
	if err != nil {
		t.Fatalf("os.MkdirTemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })

	path := filepath.Join(dir, "h.sock")
	ln, err := listenUnixSecure(path)
	if err != nil {
		t.Fatalf("listenUnixSecure: %v", err)
	}
	defer ln.Close()
	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("os.Stat: %v", err)
	}
	if perm := info.Mode().Perm(); perm != 0o600 {
		t.Fatalf("socket perm = %o, want 0600", perm)
	}
}

func TestDefaultVMMNonLinuxUnsupported(t *testing.T) {
	if runtime.GOOS == "linux" {
		t.Skip("non-linux stub test")
	}
	v := DefaultVMM()
	if _, err := v.DeviceUUID(0); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("DeviceUUID error = %v, want cuda.ErrUnsupported", err)
	}
	if _, err := v.Granularity(0); !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("Granularity error = %v, want cuda.ErrUnsupported", err)
	}
}

// TestHelperProcess is invoked as a real child subprocess by
// TestSubprocessExecUpgrade and TestSubprocessFailureAndRetry.
func TestHelperProcess(t *testing.T) {
	mode := os.Getenv("HANDOFF_HELPER_MODE")
	if mode == "" {
		return
	}

	vmm := newFakeVMM()
	switch mode {
	case "va_collide":
		vmm.CollideVAs[0x7000_0000_0000] = true
	case "crash_before_ready":
		// Adopt nothing, crash immediately.
		os.Exit(42)
	case "hang_before_ready":
		u, err := New(Options{VMM: vmm})
		if err != nil {
			fmt.Fprintf(os.Stderr, "helper hang New: %v\n", err)
			os.Exit(2)
		}
		defer u.Close()
		time.Sleep(30 * time.Second)
		os.Exit(0)
	}

	u, err := New(Options{VMM: vmm})
	if err != nil {
		fmt.Fprintf(os.Stderr, "helper New failed: %v\n", err)
		os.Exit(3)
	}
	defer u.Close()

	if !u.IsChild() || u.GenerationID() != 1 {
		fmt.Fprintf(os.Stderr, "helper unexpected child=%v gen=%d\n", u.IsChild(), u.GenerationID())
		os.Exit(4)
	}

	w, ok := u.AdoptedSlab("weights")
	if !ok || w.BaseVA != 0x7000_0000_0000 || w.Access != AccessReadOnly {
		fmt.Fprintf(os.Stderr, "helper bad weights slab: ok=%v slab=%+v\n", ok, w)
		os.Exit(5)
	}
	kv, ok := u.AdoptedSlab("kvcache")
	if !ok || kv.Access != AccessReadWrite {
		fmt.Fprintf(os.Stderr, "helper bad kvcache slab: ok=%v slab=%+v\n", ok, kv)
		os.Exit(6)
	}

	addr := os.Getenv("HANDOFF_HELPER_ADDR")
	ln, err := u.Listen("tcp", addr)
	if err != nil {
		fmt.Fprintf(os.Stderr, "helper Listen(%s): %v\n", addr, err)
		os.Exit(7)
	}
	defer ln.Close()

	if err := u.Ready(); err != nil {
		fmt.Fprintf(os.Stderr, "helper Ready: %v\n", err)
		os.Exit(8)
	}

	// Serve one TCP connection to prove the handed-off listener is live in the child.
	_ = ln.(*net.TCPListener).SetDeadline(time.Now().Add(5 * time.Second))
	conn, err := ln.Accept()
	if err != nil {
		fmt.Fprintf(os.Stderr, "helper Accept: %v\n", err)
		os.Exit(9)
	}
	_, _ = fmt.Fprintf(conn, "child-gen-%d-va-%#x", u.GenerationID(), w.BaseVA)
	_ = conn.Close()
	os.Exit(0)
}

func TestSubprocessExecUpgrade(t *testing.T) {
	parentVMM := newFakeVMM()
	parent, err := New(Options{
		RunID:          "subproc-run",
		VMM:            parentVMM,
		ExecPath:       os.Args[0],
		Args:           []string{"-test.run=^TestHelperProcess$"},
		UpgradeTimeout: 10 * time.Second,
	})
	if err != nil {
		t.Fatalf("New parent: %v", err)
	}
	defer parent.Close()

	ln, err := parent.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("parent Listen: %v", err)
	}
	addr := ln.Addr().String()

	if err := parent.RegisterSlab(SlabSpec{
		Name:          "weights",
		DeviceOrdinal: 0,
		DeviceUUID:    parentVMM.UUIDs[0],
		BaseVA:        0x7000_0000_0000,
		Size:          4 << 20,
		Granularity:   2 << 20,
		Mode:          RequireSameVA,
		Access:        AccessReadOnly,
	}, makeDummyPOSIXFD(t)); err != nil {
		t.Fatalf("RegisterSlab weights: %v", err)
	}
	if err := parent.RegisterSlab(SlabSpec{
		Name:          "kvcache",
		DeviceOrdinal: 0,
		DeviceUUID:    parentVMM.UUIDs[0],
		BaseVA:        0x7000_1000_0000,
		Size:          4 << 20,
		Granularity:   2 << 20,
		Mode:          AllowRelocate,
		Access:        AccessReadWrite,
	}, makeDummyPOSIXFD(t)); err != nil {
		t.Fatalf("RegisterSlab kvcache: %v", err)
	}

	parent.opts.Env = append(os.Environ(),
		"HANDOFF_HELPER_MODE=ok",
		"HANDOFF_HELPER_ADDR="+addr,
	)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := parent.Upgrade(ctx); err != nil {
		t.Fatalf("parent.Upgrade: %v", err)
	}

	// Parent Exit() must be closed; close parent's listener copy so the
	// connection is guaranteed to be served by the child process.
	select {
	case <-parent.Exit():
	default:
		t.Fatal("parent Exit() not closed after Upgrade")
	}
	_ = ln.Close()

	conn, err := net.DialTimeout("tcp", addr, 5*time.Second)
	if err != nil {
		t.Fatalf("dial handed-off listener %s: %v", addr, err)
	}
	defer conn.Close()
	body, err := io.ReadAll(conn)
	if err != nil {
		t.Fatalf("read from child: %v", err)
	}
	want := "child-gen-1-va-0x700000000000"
	if string(body) != want {
		t.Fatalf("child response = %q, want %q", string(body), want)
	}
}

func TestSubprocessFailureAndRetry(t *testing.T) {
	parentVMM := newFakeVMM()
	parent, err := New(Options{
		RunID:          "retry-run",
		VMM:            parentVMM,
		ExecPath:       os.Args[0],
		Args:           []string{"-test.run=^TestHelperProcess$"},
		UpgradeTimeout: 500 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("New parent: %v", err)
	}
	defer parent.Close()

	ln, err := parent.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("parent Listen: %v", err)
	}
	defer ln.Close()
	addr := ln.Addr().String()

	if err := parent.RegisterSlab(SlabSpec{
		Name:          "weights",
		DeviceOrdinal: 0,
		DeviceUUID:    parentVMM.UUIDs[0],
		BaseVA:        0x7000_0000_0000,
		Size:          2 << 20,
		Granularity:   2 << 20,
		Mode:          RequireSameVA,
		Access:        AccessReadOnly,
	}, makeDummyPOSIXFD(t)); err != nil {
		t.Fatal(err)
	}
	if err := parent.RegisterSlab(SlabSpec{
		Name:          "kvcache",
		DeviceOrdinal: 0,
		DeviceUUID:    parentVMM.UUIDs[0],
		BaseVA:        0x7000_1000_0000,
		Size:          2 << 20,
		Granularity:   2 << 20,
		Mode:          AllowRelocate,
		Access:        AccessReadWrite,
	}, makeDummyPOSIXFD(t)); err != nil {
		t.Fatal(err)
	}

	// 1. Child VA collision fails closed; parent stays live.
	parent.opts.Env = append(os.Environ(), "HANDOFF_HELPER_MODE=va_collide", "HANDOFF_HELPER_ADDR="+addr)
	if err := parent.Upgrade(context.Background()); err == nil || !strings.Contains(err.Error(), "virtual address collision") {
		t.Fatalf("va_collide Upgrade err = %v, want virtual address collision", err)
	}
	select {
	case <-parent.Exit():
		t.Fatal("parent Exit() closed after va_collide")
	default:
	}

	// 2. Child crash before Ready aborts cleanly; parent stays live.
	parent.opts.Env = append(os.Environ(), "HANDOFF_HELPER_MODE=crash_before_ready", "HANDOFF_HELPER_ADDR="+addr)
	if err := parent.Upgrade(context.Background()); err == nil {
		t.Fatal("crash_before_ready Upgrade succeeded, want error")
	}
	select {
	case <-parent.Exit():
		t.Fatal("parent Exit() closed after crash")
	default:
	}

	// 3. Child timeout before Ready aborts cleanly; parent stays live.
	parent.opts.Env = append(os.Environ(), "HANDOFF_HELPER_MODE=hang_before_ready", "HANDOFF_HELPER_ADDR="+addr)
	if err := parent.Upgrade(context.Background()); err == nil {
		t.Fatal("hang_before_ready Upgrade succeeded, want timeout error")
	}
	select {
	case <-parent.Exit():
		t.Fatal("parent Exit() closed after timeout")
	default:
	}

	// 4. Subsequent retry succeeds cleanly!
	parent.opts.UpgradeTimeout = 10 * time.Second
	parent.opts.Env = append(os.Environ(), "HANDOFF_HELPER_MODE=ok", "HANDOFF_HELPER_ADDR="+addr)
	if err := parent.Upgrade(context.Background()); err != nil {
		t.Fatalf("retry Upgrade failed: %v", err)
	}
	select {
	case <-parent.Exit():
	default:
		t.Fatal("parent Exit() not closed after successful retry")
	}
	_ = ln.Close()

	conn, err := net.DialTimeout("tcp", addr, 5*time.Second)
	if err != nil {
		t.Fatalf("dial after retry: %v", err)
	}
	defer conn.Close()
	body, err := io.ReadAll(conn)
	if err != nil {
		t.Fatalf("read after retry: %v", err)
	}
	if string(body) != "child-gen-1-va-0x700000000000" {
		t.Fatalf("child response = %q", string(body))
	}
}

func TestChildExitedBeforeReady(t *testing.T) {
	parent, err := New(Options{RunID: "run-exited", VMM: newFakeVMM()})
	if err != nil {
		t.Fatal(err)
	}
	defer parent.Close()
	pfd, cfd, err := socketPair()
	if err != nil {
		t.Fatal(err)
	}
	defer unix.Close(cfd)

	child := &childWait{done: make(chan struct{}), err: errors.New("exit status 1")}
	close(child.done)
	// A second observer must still see the closed channel.
	<-child.done

	errc := make(chan error, 1)
	go func() {
		errc <- parent.transferAndAwaitReady(context.Background(), pfd, child)
	}()
	select {
	case err := <-errc:
		if !errors.Is(err, ErrChildExited) {
			t.Fatalf("err = %v, want ErrChildExited", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("transferAndAwaitReady deadlocked after child exit")
	}
}

func TestUpgraderCloseNil(t *testing.T) {
	var nilUpgrader *Upgrader
	for range 2 {
		if err := nilUpgrader.Close(); err != nil {
			t.Fatalf("nilUpgrader.Close() = %v, want nil", err)
		}
	}
}

func TestSnapshotForHandoffConcurrentMappedSlabClose(t *testing.T) {
	for range 64 {
		r, w, err := os.Pipe()
		if err != nil {
			t.Fatalf("os.Pipe: %v", err)
		}
		_ = w.Close()
		fd, err := dupCloexec(int(r.Fd()))
		_ = r.Close()
		if err != nil {
			t.Fatalf("dupCloexec: %v", err)
		}

		ms := &MappedSlab{
			Name:        "weights",
			Size:        2 << 20,
			Granularity: 2 << 20,
			Mode:        RequireSameVA,
			FD:          fd,
		}
		u := &Upgrader{
			runID:           "race-test",
			registeredSlabs: make(map[string]*registeredSlab),
			adoptedSlabs:    map[string]*MappedSlab{"weights": ms},
			adoptedOrder:    []string{"weights"},
		}

		start := make(chan struct{})
		var wg sync.WaitGroup
		var snapErr, closeErr error
		var snapFDs []int
		var snapManifest Manifest

		wg.Add(2)
		go func() {
			defer wg.Done()
			<-start
			snapManifest, snapFDs, snapErr = u.snapshotForHandoff()
		}()
		go func() {
			defer wg.Done()
			<-start
			closeErr = ms.Close()
		}()
		close(start)
		wg.Wait()

		for _, dfd := range snapFDs {
			if err := unix.Close(dfd); err != nil {
				t.Fatalf("unix.Close(snapFD=%d): %v", dfd, err)
			}
		}
		if closeErr != nil {
			t.Fatalf("ms.Close: %v", closeErr)
		}
		if snapErr != nil {
			t.Fatalf("snapshotForHandoff raced with MappedSlab.Close: %v", snapErr)
		}
		if len(snapManifest.Slabs) != len(snapFDs) {
			t.Fatalf("manifest slabs = %d, fds = %d", len(snapManifest.Slabs), len(snapFDs))
		}
	}
}
