package cudagreen

import (
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
)

// deviceClasses returns the classes of SMs that share an instruction cache
// on the device named name with sms SMs, and where they came from. With
// CUDAGREEN_TOPOLOGY set, it reads them from that smtopology device record
// (resources "instruction cache", level "icache-100+100", sets);
// otherwise from testdata/icache.json. It skips t if neither lists the
// device. The record is read with encoding/json, not smtopology's decoder,
// so that cudagreen does not depend on the probe.
func deviceClasses(t *testing.T, name string, sms int) ([][]int, string) {
	t.Helper()
	if path := os.Getenv("CUDAGREEN_TOPOLOGY"); path != "" {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var rec struct {
			Devices []struct {
				Device struct {
					Name string `json:"name"`
					SMs  int    `json:"sms"`
				} `json:"device"`
				Resources []struct {
					Name   string `json:"name"`
					Levels []struct {
						Level string  `json:"level"`
						Sets  [][]int `json:"sets"`
					} `json:"levels"`
				} `json:"resources"`
			} `json:"devices"`
		}
		if err := json.Unmarshal(data, &rec); err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		for _, d := range rec.Devices {
			if d.Device.Name != name || d.Device.SMs != sms {
				continue
			}
			for _, r := range d.Resources {
				for _, l := range r.Levels {
					if r.Name == "instruction cache" && l.Level == "icache-100+100" {
						return l.Sets, path
					}
				}
			}
		}
		t.Skipf("%s has no instruction-cache sets for %s with %d SMs", path, name, sms)
	}
	for _, d := range readICache(t) {
		if d.Device == name && d.SMs == sms {
			return d.Groups, "testdata/icache.json"
		}
	}
	t.Skipf("testdata/icache.json has no record for %s with %d SMs", name, sms)
	return nil, ""
}

// TestNativeSplitLayout logs how the driver splits device 0's SMs: for
// groups of 2, 4, 8, 16 and 24 SMs, with and without IgnoreCoscheduling,
// the number of groups, the SMs left over and the SMs each group ran the
// probe on alone; and for explicit group sizes, whether
// cuDevSmResourceSplit accepts them. It fails if a group runs on more SMs
// than it holds or two groups of one split share an SM. It runs only with
// CUDA_GREEN_NATIVE=1 and an inherited GPU lock.
func TestNativeSplitLayout(t *testing.T) {
	dev, _, total, _ := nativeDevice(t)
	root, err := dev.DevResource(driver.DevResourceTypeSm)
	if err != nil {
		t.Fatal(err)
	}
	probeSet := func(res []driver.DevResource, limit int) []uint32 {
		t.Helper()
		desc, err := driver.DevResourceGenerateDesc(&res[0], uint32(len(res)))
		if err != nil {
			t.Fatal(err)
		}
		gctx, err := driver.NewGreenCtx(desc, dev, driver.GreenCtxDefaultStream)
		if err != nil {
			t.Fatal(err)
		}
		defer gctx.Close()
		s, err := gctx.StreamCreate(driver.StreamNonBlocking, 0)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		ctx, err := driver.CtxFromGreenCtx(gctx)
		if err != nil {
			t.Fatal(err)
		}
		// Close the probe before gctx: a t.Cleanup would run after the
		// deferred gctx.Close and set a destroyed context current.
		probe, err := NewSMProbe(ctx, probeGridPerSM*total)
		if err != nil {
			t.Fatal(err)
		}
		defer probe.Close()
		if err := probe.Launch(s); err != nil {
			t.Fatal(err)
		}
		smids, err := probe.Read()
		if err != nil {
			t.Fatal(err)
		}
		spread, err := CheckSMSpread(smids, limit)
		if err != nil {
			t.Error(err)
		}
		return spread.SMs
	}
	for _, flags := range []driver.DevsmresourcesplitbycountFlags{0, driver.DevSmResourceSplitIgnoreSmCoscheduling} {
		for _, granule := range []int{2, 4, 8, 16, 24} {
			groups := make([]driver.DevResource, total/granule)
			n := uint32(len(groups))
			var rem driver.DevResource
			if err := driver.DevSmResourceSplitByCount(&groups[0], &n, &root, &rem, flags, uint32(granule)); err != nil {
				t.Logf("split by %d, flags %#x: %v", granule, uint32(flags), err)
				continue
			}
			owner := map[uint32]int{}
			var layout []string
			for i := range groups[:n] {
				size := int(groups[i].Sm().SmCount)
				sms := probeSet(groups[i:i+1], size)
				layout = append(layout, fmt.Sprint(sms))
				for _, sm := range sms {
					if j, ok := owner[sm]; ok {
						t.Errorf("split by %d, flags %#x: SM %d ran blocks of groups %d and %d", granule, uint32(flags), sm, j, i)
					}
					owner[sm] = i
				}
			}
			t.Logf("split by %d, flags %#x: %d groups, %d SMs left over: %v", granule, uint32(flags), n, rem.Sm().SmCount, layout)
		}
	}
	for _, sizes := range [][]uint32{{8, 40}, {2, 2, 4, 8, 32}, {1, 47}} {
		params := make([]driver.CuDevSmResourceGroupParams, len(sizes))
		for i, c := range sizes {
			params[i].SmCount = c
		}
		res := make([]driver.DevResource, len(sizes))
		var rem driver.DevResource
		err := driver.DevSmResourceSplit(&res[0], uint32(len(sizes)), &root, &rem, 0, &params[0])
		if err != nil {
			t.Logf("explicit split %v: %v", sizes, err)
			continue
		}
		var layout []string
		for i := range res {
			layout = append(layout, fmt.Sprint(probeSet(res[i:i+1], int(res[i].Sm().SmCount))))
		}
		t.Logf("explicit split %v: %v, %d SMs left over", sizes, layout, rem.Sm().SmCount)
	}
}

// TestNativeOpenGroupsGraph checks which CUDA graphs replayed in a
// partition opened from non-adjacent groups stay on the partition's SMs.
// It opens class 0's partition as TestNativeOpenGroups does and runs the
// probe as a graph, each replayed three times:
//
//   - captured on the partition's stream, which must stay within class 0
//     on every replay;
//   - node-ctx, a kernel node given the partition's context, which must
//     stay within class 0 on every replay;
//   - node-primary, a kernel node whose function was loaded in the primary
//     context, as a launch descriptor built outside the partition has,
//     which must leave class 0 on some replay;
//   - node-func-green and node-func-primary, kernel nodes whose function
//     was loaded in the partition's context, added to the graph with the
//     partition's or the primary context current, which are logged and not
//     checked.
//
// Each subtest keeps one thread, so the context current while a graph is
// built is the one it names. Every node graph is launched from the primary
// context. It runs only with CUDA_GREEN_NATIVE=1 and an inherited GPU lock.
func TestNativeOpenGroupsGraph(t *testing.T) {
	dev, _, total, _ := nativeDevice(t)
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	classes, src := deviceClasses(t, name, total)
	g := Granularity{Min: 2, Alignment: 2, IgnoreCoscheduling: true}
	groupSMs, err := GroupSMs(dev, g)
	if err != nil {
		t.Fatal(err)
	}
	sets, err := ClassGroups(groupSMs, classes)
	if err != nil {
		t.Fatal(err)
	}
	p, err := OpenGroups(dev, g, sets[:1])
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	want := make([]uint32, 0, len(classes[0]))
	for _, sm := range classes[0] {
		want = append(want, uint32(sm))
	}
	slices.Sort(want)
	t.Logf("class 0 from %s: groups %v, SMs %v", src, sets[0], want)

	ctx, err := driver.CtxFromGreenCtx(p.GreenCtx(0))
	if err != nil {
		t.Fatal(err)
	}
	primary, err := dev.PrimaryCtxRetain()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.PrimaryCtxRelease() })
	// lock keeps a subtest on one thread, so that the context current
	// while it builds a graph is the one it chose.
	lock := func(t *testing.T) {
		runtime.LockOSThread()
		t.Cleanup(runtime.UnlockOSThread)
	}
	// nodeGraph builds a one-node graph of the probe with built current.
	nodeGraph := func(t *testing.T, probe *SMProbe, params driver.KernelNodeParams, built driver.Context) driver.Graph {
		t.Helper()
		if err := built.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		return kernelNodeGraph(t, probe, params)
	}
	// replay runs graph three times from launchCtx and reports whether
	// some replay ran a block outside class 0.
	replay := func(t *testing.T, probe *SMProbe, graph driver.Graph, launchCtx driver.Context, s driver.Stream) bool {
		t.Helper()
		escaped := false
		defer graph.Destroy()
		if err := launchCtx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		exec, err := graph.Instantiate(0)
		if err != nil {
			t.Fatal(err)
		}
		defer exec.Close()
		for r := range 3 {
			if err := probe.Reset(); err != nil {
				t.Fatal(err)
			}
			if err := launchCtx.SetCurrent(); err != nil {
				t.Fatal(err)
			}
			if err := exec.Launch(s); err != nil {
				t.Fatal(err)
			}
			if err := driver.CtxSynchronize(); err != nil {
				t.Fatal(err)
			}
			smids, err := probe.Read()
			if err != nil {
				t.Fatal(err)
			}
			spread, _ := CheckSMSpread(smids, len(smids))
			t.Logf("replay %d: %d blocks on SMs %v", r, spread.Blocks, spread.SMs)
			for _, sm := range spread.SMs {
				if _, ok := slices.BinarySearch(want, sm); !ok {
					t.Logf("replay %d ran a block on SM %d, outside class 0 %v", r, sm, want)
					escaped = true
					break
				}
			}
		}
		return escaped
	}
	inside := func(t *testing.T, escaped bool) {
		t.Helper()
		if escaped {
			t.Errorf("a replay left class 0 %v", want)
		}
	}
	t.Run("captured", func(t *testing.T) {
		lock(t)
		probe := newProbe(t, ctx, probeGridPerSM*total)
		s := p.Stream(0)
		if err := ctx.SetCurrent(); err != nil {
			t.Fatal(err)
		}
		if err := probe.Reset(); err != nil {
			t.Fatal(err)
		}
		if err := s.BeginCapture(driver.StreamCaptureModeRelaxed); err != nil {
			t.Fatal(err)
		}
		launchErr := probe.launch(s)
		graph, err := s.EndCapture()
		if launchErr != nil {
			t.Fatal(launchErr)
		}
		if err != nil {
			t.Fatal(err)
		}
		inside(t, replay(t, probe, graph, ctx, s))
	})
	t.Run("node-ctx", func(t *testing.T) {
		lock(t)
		probe := newProbe(t, ctx, probeGridPerSM*total)
		lib, err := driver.LibraryLoadData([]byte(SMProbePTX), nil, nil, 0, nil, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { lib.Close() })
		kern, err := lib.Kernel("smid_probe")
		if err != nil {
			t.Fatal(err)
		}
		inside(t, replay(t, probe, nodeGraph(t, probe, driver.KernelNodeParams{Kern: kern, Ctx: ctx}, primary), primary, 0))
	})
	t.Run("node-primary", func(t *testing.T) {
		lock(t)
		probe := newProbe(t, ctx, probeGridPerSM*total)
		var fn driver.Function
		err := withCurrent(primary, func() error {
			mod, err := driver.ModuleLoadData([]byte(SMProbePTX))
			if err != nil {
				return err
			}
			t.Cleanup(func() { withCurrent(primary, mod.Close) })
			fn, err = mod.Function("smid_probe")
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		if !replay(t, probe, nodeGraph(t, probe, driver.KernelNodeParams{Func: fn}, primary), primary, 0) {
			t.Errorf("every replay stayed in class 0 %v; this graph was expected to escape the partition", want)
		}
	})
	for _, built := range []struct {
		name string
		ctx  driver.Context
	}{{"green", ctx}, {"primary", primary}} {
		t.Run("node-func-"+built.name, func(t *testing.T) {
			lock(t)
			probe := newProbe(t, ctx, probeGridPerSM*total)
			escaped := replay(t, probe, nodeGraph(t, probe, driver.KernelNodeParams{Func: probe.Function()}, built.ctx), primary, 0)
			t.Logf("finding, not checked: left class 0: %v", escaped)
		})
	}
}
