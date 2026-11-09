//go:build cudafabric_native

package cudafabric

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/rankgroup"
)

// TestNativeFallback exercises real allocations and kernels. The coordinator
// runs it on L4 twice: remote device 0 (two contexts) and 1 (two GPUs).
func TestNativeFallback(t *testing.T) {
	if os.Getenv("CUDAFABRIC_NATIVE") != "1" {
		t.Skip("set CUDAFABRIC_NATIVE=1 under the owned GPU lock")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatal(err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(driver.Init(0))
	d, err := driver.DeviceGet(0)
	must(err)
	c, probeErr := Probe(d)
	t.Logf("capability=%+v error=%v", c, probeErr)
	if !errors.Is(probeErr, cudaerrors.ErrUnsupported) {
		t.Fatalf("expected unsupported fabric on qualification host: %v", probeErr)
	}
	remoteIndex := 0
	if v := os.Getenv("CUDAFABRIC_REMOTE_DEVICE"); v != "" {
		remoteIndex, err = strconv.Atoi(v)
		must(err)
	}
	rd, err := driver.DeviceGet(remoteIndex)
	must(err)
	localCtx, err := driver.NewContext(d, 0)
	must(err)
	defer localCtx.Close()
	remoteCtx, err := driver.NewContext(rd, 0)
	must(err)
	defer remoteCtx.Close()
	const n = 256
	remote, err := driver.MemAllocBytes(n)
	must(err)
	defer func() { must(remoteCtx.SetCurrent()); must(remote.Free()) }()
	must(localCtx.SetCurrent())
	local, err := driver.MemAllocBytes(n)
	must(err)
	defer func() { must(localCtx.SetCurrent()); must(local.Free()) }()
	var observed []Transfer
	tr, err := NewTransport(Config{Device: d, Local: local, Remote: remote, LocalContext: localCtx, RemoteContext: remoteCtx, Capacity: n, Observe: func(r Transfer) { observed = append(observed, r) }})
	must(err)
	defer tr.Close()
	if os.Getenv("CUDAFABRIC_MUTANT") == "transport" {
		// Redirect the actual copy to local memory; the remote oracle is unchanged.
		impl := tr.(*transport)
		impl.cfg.Remote = impl.cfg.Local
		impl.cfg.RemoteContext = impl.cfg.LocalContext
	}
	a, b := make([]uint32, n/4), make([]uint32, n/4)
	for i := range a {
		a[i] = uint32(i*i + 7)
		b[i] = uint32(i + 3)
	}
	setRemote := func(v []uint32) {
		must(remoteCtx.SetCurrent())
		must(remote.CopyFromHost(v))
		must(localCtx.SetCurrent())
	}
	readRemote := func() []uint32 {
		out := make([]uint32, len(a))
		must(remoteCtx.SetCurrent())
		must(remote.CopyToHost(out))
		must(localCtx.SetCurrent())
		return out
	}
	equal := func(got, want []uint32) {
		for i := range want {
			w := want[i]
			if os.Getenv("CUDAFABRIC_MUTANT") == "expected" && i == 0 {
				w++
			}
			if got[i] != w {
				t.Fatalf("element %d=%d want %d", i, got[i], w)
			}
		}
	}
	must(local.CopyFromHost(a))
	setRemote(b)
	must(tr.Put(n))
	must(tr.Wait())
	equal(readRemote(), a)
	setRemote(b)
	must(tr.Get(n))
	must(tr.Wait())
	got := make([]uint32, len(a))
	must(local.CopyToHost(got))
	equal(got, b)
	must(local.CopyFromHost(a))
	setRemote(b)
	must(tr.Reduce(n))
	must(tr.Wait())
	sum := make([]uint32, len(a))
	for i := range sum {
		sum[i] = a[i] + b[i]
	}
	equal(readRemote(), sum)
	if len(observed) != 3 {
		t.Fatalf("observed %d operations", len(observed))
	}
	for _, r := range observed {
		if r.Backend != "peer" || r.Err != nil {
			t.Fatalf("bad observation %+v", r)
		}
	}
}

func TestNativeRankgroupStreams(t *testing.T) {
	if os.Getenv("CUDAFABRIC_NATIVE") != "1" {
		t.Skip("set CUDAFABRIC_NATIVE=1 under the owned GPU lock")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatal(err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	g, err := rankgroup.OnDevice(dev, 2, rankgroup.Streams)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	err = g.Do(func() (err error) {
		d, err := driver.DeviceGet(0)
		if err != nil {
			return err
		}
		c, err := driver.CtxGetCurrent()
		if err != nil {
			return err
		}
		a, err := driver.MemAllocBytes(256)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, a.Free()) }()
		b, err := driver.MemAllocBytes(256)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, b.Free()) }()
		av, bv := make([]uint32, 64), make([]uint32, 64)
		for i := range av {
			av[i] = uint32(i + 1)
			bv[i] = uint32(2*i + 3)
		}
		if err = a.CopyFromHostAsync(av, g.Stream(0)); err != nil {
			return err
		}
		if err = b.CopyFromHostAsync(bv, g.Stream(1)); err != nil {
			return err
		}
		if err = g.Synchronize(); err != nil {
			return err
		}
		runtime.KeepAlive(av)
		runtime.KeepAlive(bv)
		tr, err := NewTransport(Config{Device: d, Local: a, Remote: b, LocalContext: c, RemoteContext: c, Capacity: 256})
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, tr.Close()) }()
		if os.Getenv("CUDAFABRIC_MUTANT") == "transport" {
			// Reduce into the source, leaving the independently checked destination unchanged.
			impl := tr.(*transport)
			impl.cfg.Remote = impl.cfg.Local
			impl.cfg.RemoteContext = impl.cfg.LocalContext
		}
		if err = tr.Reduce(256); err != nil {
			return err
		}
		if err = tr.Wait(); err != nil {
			return err
		}
		got := make([]uint32, 64)
		if err = b.CopyToHost(got); err != nil {
			return err
		}
		for i, v := range got {
			want := av[i] + bv[i]
			if os.Getenv("CUDAFABRIC_MUTANT") == "expected" && i == 0 {
				want++
			}
			if v != want {
				return fmt.Errorf("rankgroup streams element %d=%d want %d", i, v, want)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}
