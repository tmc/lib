package nvl72

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestCapability(t *testing.T) {
	good := Capability{peersRead: true, Major: 10, DriverVersion: 13050, Attributes: map[driver.DeviceAttribute]int32{driver.DevAttrLogicalEndpointUnicastSupported: 1}, Peers: []driver.Device{1}}
	for _, tc := range []struct {
		name   string
		mutate func(*Capability)
		want   string
	}{
		{"supported", func(*Capability) {}, ""},
		{"l4", func(c *Capability) { c.Major = 8; c.Minor = 9 }, "architecture"},
		{"old_driver", func(c *Capability) { c.DriverVersion = 13000 }, "driver"},
		{"single_gpu", func(c *Capability) { c.Peers = nil }, "peer"},
		{"no_attribute", func(c *Capability) {
			c.Attributes = map[driver.DeviceAttribute]int32{driver.DevAttrLogicalEndpointUnicastSupported: 0}
		}, "attribute"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := good
			tc.mutate(&c)
			err := c.validate()
			if tc.want == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if !errors.Is(err, cuda.ErrUnsupported) || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want unsupported %s", err, tc.want)
			}
		})
	}
}
func TestEndpointLayout(t *testing.T) {
	var p driver.LogicalEndpointProp
	if unsafe.Sizeof(p) != 24 || unsafe.Offsetof(p.AnonymousUnion) != 4 || unsafe.Offsetof(p.Size) != 8 || unsafe.Offsetof(p.IpcHandleTypes) != 16 || unsafe.Offsetof(p.Flags) != 20 {
		t.Fatalf("unexpected logical endpoint ABI: size=%d", unsafe.Sizeof(p))
	}
	p.Unicast().Device = 37
	if p.Multicast().NumDevices != 37 {
		t.Fatal("union storage differs")
	}
	var e Endpoint
	if err := e.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := e.ID(); err == nil {
		t.Fatal("closed ID admitted")
	}
	if _, err := e.Ready(); err == nil {
		t.Fatal("closed query admitted")
	}
}
func TestEmit(t *testing.T) {
	for _, arch := range []string{"sm_100a", "sm_103a", "sm_121a"} {
		for _, op := range []Operation{Put, Get, Reduce, PullReduce} {
			t.Run(arch+"/"+string(op), func(t *testing.T) {
				src, err := (FabricPlan{op, 256, arch}).EmitPTX()
				if err != nil {
					t.Fatal(err)
				}
				if err := checkRegisters(src); err != nil {
					t.Fatal(err)
				}
				if checkRegisters(strings.Replace(src, "%thread,", "%tid,", 1)) == nil {
					t.Error("register shadowing the thread index admitted")
				}
				m, err := ptx.ParseString(src)
				if err != nil {
					t.Fatal(err)
				}
				if err = m.AuditVersion("fabric_transfer"); err != nil {
					t.Fatal(err)
				}
				if err = m.AuditArchitecture("fabric_transfer"); err != nil {
					t.Fatal(err)
				}
				if err = checkCompletion(src); err != nil {
					t.Fatal(err)
				}
				mutant := strings.ReplaceAll(src, "fabric.wait.sync_restrict::read 0;", "")
				if checkCompletion(mutant) == nil {
					t.Fatal("missing-wait mutant admitted")
				}
				tx := "16"
				if op == Get || op == PullReduce {
					tx = "256"
				}
				if !strings.Contains(src, "%state, [bar], "+tx+";") {
					t.Fatal("wrong completion count")
				}
				if strings.Contains(src, "sync_restrict::reads") {
					t.Fatal("deprecated no-op emitted")
				}
			})
		}
	}
}

// Check the emitted lifecycle in order, so a token appearing in a comment or
// after arrival cannot satisfy the missing-wait control.
func checkCompletion(src string) error {
	for _, token := range []string{"mbarrier.init.layout::v1", "fabric.try_", "fabric.submit.commit_group;", "fabric.wait.sync_restrict::read 0;", "mbarrier.arrive.expect_tx", "mbarrier.try_wait.phase_type::primary", "@%failed bra CLEANUP;", "mbarrier.inval"} {
		i := strings.Index(src, token)
		if i < 0 {
			return errors.New("missing or misordered " + token)
		}
		src = src[i+len(token):]
	}
	return nil
}

// specialRegister matches a .reg declaration list naming a PTX special
// register. ptxas 13.5 then reads "%tid.x" as the declared register with a
// video selector and refuses the kernel.
var specialRegister = regexp.MustCompile(`(?m)^\s*\.reg\s+\.\w+\s+.*%(tid|ntid|laneid|warpid|nwarpid|ctaid|nctaid|smid|nsmid|gridid|clock|clock64|globaltimer)\b[^.]`)

// checkRegisters reports a register declaration that shadows a special register.
func checkRegisters(src string) error {
	if m := specialRegister.FindString(src); m != "" {
		return fmt.Errorf("register declaration shadows a special register: %s", strings.TrimSpace(m))
	}
	return nil
}

func TestInvalidPlan(t *testing.T) {
	for _, p := range []FabricPlan{{Put, 0, "sm_100a"}, {Put, 17, "sm_100a"}, {Put, 32784, "sm_100a"}, {Put, 16, "sm_89"}, {"bad", 16, "sm_100a"}} {
		if _, err := p.EmitPTX(); err == nil {
			t.Fatalf("admitted %+v", p)
		}
	}
}

func TestEndpointOwnership(t *testing.T) {
	sentinel := errors.New("injected failure")
	var events []string
	failDestroy, failRelease := true, false
	reserve := func(uint32) (driver.LogicalEndpointId, error) { events = append(events, "reserve"); return 9, nil }
	create := func(driver.LogicalEndpointId) error { events = append(events, "create"); return nil }
	destroy := func(driver.LogicalEndpointId) error {
		events = append(events, "destroy")
		if failDestroy {
			return sentinel
		}
		return nil
	}
	release := func(driver.LogicalEndpointId, uint32) error {
		events = append(events, "release")
		if failRelease {
			return sentinel
		}
		return nil
	}
	e, err := newEndpointWith(create, reserve, release, destroy)
	if err != nil {
		t.Fatal(err)
	}
	if !errors.Is(e.Close(), sentinel) || !e.created || !e.reserved {
		t.Fatal("destroy failure lost ownership")
	}
	failDestroy = false
	failRelease = true
	if !errors.Is(e.Close(), sentinel) || e.created || !e.reserved {
		t.Fatal("release failure lost reservation")
	}
	failRelease = false
	if err = e.Close(); err != nil {
		t.Fatal(err)
	}
	if err = e.Close(); err != nil {
		t.Fatal(err)
	}
	if strings.Join(events, ",") != "reserve,create,destroy,destroy,release,release" {
		t.Fatal(events)
	}
	events = nil
	create = func(driver.LogicalEndpointId) error { return sentinel }
	e, err = newEndpointWith(create, reserve, release, destroy)
	if !errors.Is(err, sentinel) || e != nil || strings.Join(events, ",") != "reserve,release" {
		t.Fatalf("create cleanup: %v %v %v", e, err, events)
	}
	failRelease = true
	e, err = newEndpointWith(create, reserve, release, destroy)
	if e == nil || !e.reserved || e.created || !errors.Is(err, sentinel) {
		t.Fatal("failed cleanup lost reservation")
	}
	failRelease = false
	if err = e.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestClosedTransportObservations(t *testing.T) {
	var observations []Transfer
	tr := &transport{closed: true, cfg: FabricConfig{Observe: func(r Transfer) { observations = append(observations, r) }}}
	for _, op := range []Operation{Put, Get, Reduce} {
		if err := tr.run(op, 16); err == nil || !strings.Contains(err.Error(), string(op)) {
			t.Fatal(err)
		}
		if tr.Wait() == nil {
			t.Fatal("Wait lost error")
		}
	}
	if len(observations) != 3 {
		t.Fatal(observations)
	}
}

func TestObservationSpan(t *testing.T) {
	r := Transfer{Operation: Get, Backend: "fabric", Device: 0, RemoteDevice: 1, Endpoint: 7, Bytes: 256, Start: time.Unix(0, 100), End: time.Unix(0, 200), Err: fmt.Errorf("operation: %w", &completionError{1, 9})}
	s, err := r.Span(cudaprof.DeterministicTraceID("capture"), "", "op1")
	if err != nil {
		t.Fatal(err)
	}
	if s.Attrs["transfer.source_device"] != 1 || s.Attrs["transfer.destination_device"] != 0 || s.Attrs["transfer.report"] != uint8(9) || s.Status != 2 {
		t.Fatalf("lost direction/status: %+v", s)
	}
	if _, ok := s.Attrs["transfer.host_gbps"]; ok {
		t.Fatal("failed bytes promoted to throughput")
	}
	if _, err = cudaprof.InspectExport([]cudaprof.Span{s}); err != nil {
		t.Fatal(err)
	}
}

func TestConcurrentClosedTransport(t *testing.T) {
	tr := &transport{closed: true}
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); _ = tr.Put(16); _ = tr.Wait(); _ = tr.Close() }()
	}
	wg.Wait()
}

func TestFabricSizeLimit(t *testing.T) {
	tr := &transport{fabric: true, cfg: FabricConfig{Capacity: 65536}}
	for _, op := range []Operation{Put, Get, Reduce} {
		if err := tr.run(op, 65536); err == nil || !strings.Contains(err.Error(), "exceeds limit 32768") {
			t.Fatalf("%s oversized transfer: %v", op, err)
		}
	}
}
