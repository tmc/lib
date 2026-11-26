package nativecontrol_test

import (
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

// apiCBID names one runtime or driver API callback.
type apiCBID struct {
	Domain string
	CBID   uint32
}

// apiCallsRecord is one part of the producer's per-cbid counts of the API
// calls whose records it did not keep.
type apiCallsRecord struct {
	Window uint64            `json:"window"`
	Final  bool              `json:"final"`
	Domain string            `json:"domain"`
	Part   uint64            `json:"part"`
	Last   bool              `json:"last"`
	Calls  map[string]uint64 `json:"calls"`
}

// apiCallsTotals is the finalized record's account of those calls.
type apiCallsTotals struct {
	Mode    string `json:"mode"`
	Runtime uint64 `json:"runtime"`
	Driver  uint64 `json:"driver"`
}

// referencedName matches the cupti package's name for every runtime and
// driver cbid whose calls an activity record names by correlation id: kernel
// and graph launches, copies and memsets, and the calls the synchronization
// kind reports. It is the test's own reading of the CUPTI headers, kept apart
// from the producer's generated table: the cupti package's names come from a
// different generator, so a cbid the table gets wrong disagrees here.
var referencedName = regexp.MustCompile(`^(Runtime|Driver)CBID(` +
	`Cu(da)?(Graph)?Launch(Kernel|Cooperative|Grid|Ptsz|V[0-9]|$)|` +
	`Cu(da)?Stream(Begin|End)Capture|` +
	`Cu(da)?Graph(Instantiate|AddKernelNode|AddNode)|` +
	`Cu(da|64)?Mem(cpy|set)|` +
	`Cu(da)?(Event|Stream)(Synchronize|Query)(Ptsz|V[0-9]|$)|` +
	`Cu(da)?StreamWaitEvent(Ptsz|V[0-9]|$)|` +
	`CuCtxSynchronize|Cuda(Device|Thread|ExecutionCtx)Synchronize|` +
	`(CuCtx|CuGreenCtx|CudaExecutionCtx)WaitEvent)`)

// withdrawnReferencedDriver lists the driver copy and memset CBIDs whose C
// identifiers CUDA 13.5 replaced with cuda<N> placeholders while keeping the
// numeric slots and deprecated Go aliases in the cupti package. A driver that
// still implements those entry points delivers the same numeric CBIDs, so the
// producer's union table retains them.
var withdrawnReferencedDriver = map[cupti.DriverTraceCBID]bool{
	cupti.DriverCBIDCu64MemcpyHtoD:        true,
	cupti.DriverCBIDCu64MemcpyDtoH:        true,
	cupti.DriverCBIDCu64MemcpyDtoD:        true,
	cupti.DriverCBIDCu64MemcpyDtoA:        true,
	cupti.DriverCBIDCu64MemcpyAtoD:        true,
	cupti.DriverCBIDCu64Memcpy3D:          true,
	cupti.DriverCBIDCu64MemcpyHtoDAsync:   true,
	cupti.DriverCBIDCu64MemcpyDtoHAsync:   true,
	cupti.DriverCBIDCu64MemcpyDtoDAsync:   true,
	cupti.DriverCBIDCu64Memcpy3DAsync:     true,
	cupti.DriverCBIDCu64MemsetD8:          true,
	cupti.DriverCBIDCu64MemsetD16:         true,
	cupti.DriverCBIDCu64MemsetD32:         true,
	cupti.DriverCBIDCu64MemsetD2D8:        true,
	cupti.DriverCBIDCu64MemsetD2D16:       true,
	cupti.DriverCBIDCu64MemsetD2D32:       true,
	cupti.DriverCBIDCu64MemsetD8Async:     true,
	cupti.DriverCBIDCu64MemsetD16Async:    true,
	cupti.DriverCBIDCu64MemsetD32Async:    true,
	cupti.DriverCBIDCu64MemsetD2D8Async:   true,
	cupti.DriverCBIDCu64MemsetD2D16Async:  true,
	cupti.DriverCBIDCu64MemsetD2D32Async:  true,
	cupti.DriverCBIDCu64Memcpy2D:          true,
	cupti.DriverCBIDCu64Memcpy2DUnaligned: true,
	cupti.DriverCBIDCu64Memcpy2DAsync:     true,
	cupti.DriverCBIDCuMemcpyV2:            true,
}

func isReferencedCBID(domain string, cbid uint32, name string) bool {
	if referencedName.MatchString(name) {
		return true
	}
	return domain == "driver" && withdrawnReferencedDriver[cupti.DriverTraceCBID(cbid)]
}

// cbidName is the cupti package's name for a cbid of domain.
func cbidName(domain string, cbid uint32) string {
	if domain == "driver" {
		return cupti.DriverTraceCBID(cbid).String()
	}
	return cupti.RuntimeTraceCBID(cbid).String()
}

// finalAPICalls merges the parts of the producer's final api_calls set into
// per-domain counts, failing the test if a domain's set is missing or
// unterminated.
func finalAPICalls(t *testing.T, c capture) map[string]map[uint32]uint64 {
	t.Helper()
	return apiCallsSet(t, c, func(r apiCallsRecord) bool { return r.Final })
}

// apiCallsSet merges the api_calls parts that keep selects.
func apiCallsSet(t *testing.T, c capture, keep func(apiCallsRecord) bool) map[string]map[uint32]uint64 {
	t.Helper()
	out := map[string]map[uint32]uint64{}
	last := map[string]bool{}
	for _, r := range c.apiCalls {
		if !keep(r) {
			continue
		}
		if out[r.Domain] == nil {
			out[r.Domain] = map[uint32]uint64{}
		}
		for k, n := range r.Calls {
			cbid, err := strconv.ParseUint(k, 10, 32)
			if err != nil {
				t.Fatalf("api_calls key %q: %v", k, err)
			}
			out[r.Domain][uint32(cbid)] += n
		}
		last[r.Domain] = last[r.Domain] || r.Last
	}
	for _, d := range []string{"runtime", "driver"} {
		if !last[d] {
			t.Errorf("no terminated api_calls set for the %s domain", d)
		}
	}
	return out
}

func sum(m map[uint32]uint64) uint64 {
	var n uint64
	for _, v := range m {
		n += v
	}
	return n
}

// TestAPIRecordsKeepOnlyReferenced has the stub call every runtime and driver
// cbid CUPTI 13.4 defines, and a few past the end, cbid c 1+c%3 times. A
// referenced cbid must reach the journal once per call and never be counted;
// any other cbid must be counted once per call and never reach the journal.
// The final counts must be the finalized totals and the last window's, and a
// window taken between the two domains must already hold the runtime counts
// and no driver counts, which is what cumulative means.
func TestAPIRecordsKeepOnlyReferenced(t *testing.T) {
	limits := map[string]uint32{
		"runtime": uint32(cupti.RuntimeCBIDSize) + 8,
		"driver":  uint32(cupti.DriverCBIDSize) + 8,
	}
	result, status, captures := runEnv(t, []string{"CUDAPROF_WINDOW_MS=10", "CUDAPROF_DRIVER_ACTIVITY=1"}, "api-records",
		strconv.FormatUint(uint64(limits["runtime"]), 10), strconv.FormatUint(uint64(limits["driver"]), 10), "150")
	var offered uint64
	for _, limit := range limits {
		for cbid := range limit {
			offered += uint64(1 + cbid%3)
		}
	}
	if status.ExitStatus() != 0 || result.Offered != offered {
		t.Fatalf("harness exited %v having offered %d API records, want 0 and %d", status, result.Offered, offered)
	}
	c := only(t, captures)
	if c.finalized == nil {
		t.Fatal("no finalized record")
	}
	if c.capability.APIRecordMode != "referenced" || !c.capability.APIRecords {
		t.Errorf("capability api_record_mode = %q api_records = %v, want referenced and true", c.capability.APIRecordMode, c.capability.APIRecords)
	}

	final := finalAPICalls(t, c)
	referenced := map[string]uint64{}
	for domain, limit := range limits {
		for cbid := range limit {
			want := uint64(1 + cbid%3)
			name := cbidName(domain, cbid)
			kept, counted := c.apiRecords[apiCBID{domain, cbid}], final[domain][cbid]
			if isReferencedCBID(domain, cbid, name) {
				referenced[domain]++
				if kept != want || counted != 0 {
					t.Errorf("referenced %s %d (%s): %d records kept and %d counted, want %d kept", domain, cbid, name, kept, counted, want)
				}
				continue
			}
			if kept != 0 || counted != want {
				t.Errorf("unreferenced %s %d (%s): %d records kept and %d counted, want %d counted", domain, cbid, name, kept, counted, want)
			}
		}
		for cbid := range final[domain] {
			if cbid >= limit {
				t.Errorf("%s cbid %d counted, but the stub never called it", domain, cbid)
			}
		}
	}
	for domain, n := range referenced {
		if got := c.capability.APIReferencedCBIDs[domain]; got != n {
			t.Errorf("capability says %d %s cbids are referenced; the cupti names say %d", got, domain, n)
		}
	}

	fin := c.finalized.APICalls
	if fin.Mode != "referenced" || fin.Runtime != sum(final["runtime"]) || fin.Driver != sum(final["driver"]) {
		t.Errorf("finalized api_calls = %+v, final counts sum to runtime %d driver %d", fin, sum(final["runtime"]), sum(final["driver"]))
	}
	if len(c.windows) == 0 {
		t.Fatal("no windows")
	}
	if w := c.windows[len(c.windows)-1].APIUnreferenced; w["runtime"] != fin.Runtime || w["driver"] != fin.Driver {
		t.Errorf("final window api_unreferenced = %v, finalized %+v", w, fin)
	}

	// The window sets before the final one, in order: each must hold no less
	// than the one before it, and one must fall in the pause.
	type key struct{ window uint64 }
	var windows []uint64
	seen := map[key]bool{}
	for _, r := range c.apiCalls {
		if !r.Final && !seen[key{r.Window}] {
			seen[key{r.Window}] = true
			windows = append(windows, r.Window)
		}
	}
	paused := false
	var prev map[string]map[uint32]uint64
	for _, w := range windows {
		set := apiCallsSet(t, c, func(r apiCallsRecord) bool { return !r.Final && r.Window == w })
		for domain, counts := range prev {
			for cbid, n := range counts {
				if set[domain][cbid] < n {
					t.Errorf("window %d counts %s cbid %d %d times, an earlier window %d", w, domain, cbid, set[domain][cbid], n)
				}
			}
		}
		if len(set["driver"]) == 0 && sum(set["runtime"]) == fin.Runtime {
			paused = true
		}
		prev = set
	}
	if !paused {
		t.Errorf("none of %d windows held the runtime counts without the driver's; the pause between them was 150 ms at a 10 ms period", len(windows))
	}
}

// TestAPIRecordModes checks what each setting of CUDAPROF_API_RECORDS, and of
// the older CUDAPROF_API_ACTIVITY, collects and that the capability record
// names the mode that ran.
func TestAPIRecordModes(t *testing.T) {
	const limit = 320 // past cudaLaunchKernel_v7000 (211) and cuLaunchKernel (307)
	all := uint64(0)
	for cbid := range uint32(limit) {
		all += 2 * uint64(1+cbid%3)
	}
	tests := []struct {
		name    string
		env     []string
		mode    string
		failure string
	}{
		{"default", nil, "referenced", ""},
		{"referenced", []string{"CUDAPROF_API_RECORDS=referenced"}, "referenced", ""},
		{"all", []string{"CUDAPROF_API_RECORDS=all"}, "all", ""},
		{"off", []string{"CUDAPROF_API_RECORDS=off"}, "off", ""},
		{"api activity 0 is off", []string{"CUDAPROF_API_ACTIVITY=0"}, "off", ""},
		{"api activity 1 is the default", []string{"CUDAPROF_API_ACTIVITY=1"}, "referenced", ""},
		{"api records wins", []string{"CUDAPROF_API_ACTIVITY=0", "CUDAPROF_API_RECORDS=all"}, "all", ""},
		{"unknown value", []string{"CUDAPROF_API_RECORDS=most"}, "referenced", "CUDAPROF_API_RECORDS"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result, status, captures := runEnv(t, append([]string{"CUDAPROF_GRAPH_TRACE=node"}, tt.env...), "api-records", strconv.Itoa(limit), strconv.Itoa(limit), "0")
			if status.ExitStatus() != 0 {
				t.Fatalf("harness exited %v", status)
			}
			c := only(t, captures)
			if c.finalized == nil {
				t.Fatal("no finalized record")
			}
			if c.capability.APIRecordMode != tt.mode || c.capability.APIRecords != (tt.mode != "off") || c.finalized.APICalls.Mode != tt.mode {
				t.Errorf("capability api_record_mode %q api_records %v, finalized mode %q; want %q",
					c.capability.APIRecordMode, c.capability.APIRecords, c.finalized.APICalls.Mode, tt.mode)
			}
			var kept uint64
			for _, n := range c.apiRecords {
				kept += n
			}
			counted := c.finalized.APICalls.Runtime + c.finalized.APICalls.Driver
			switch tt.mode {
			case "all":
				if result.Offered != all || kept != all || counted != 0 || len(c.apiCalls) != 0 {
					t.Errorf("offered %d, kept %d, counted %d in %d api_calls records; want %d kept and none counted", result.Offered, kept, counted, len(c.apiCalls), all)
				}
			case "off":
				if result.Offered != 0 || kept != 0 || counted != 0 || len(c.apiCalls) != 0 {
					t.Errorf("offered %d, kept %d, counted %d in %d api_calls records; want nothing", result.Offered, kept, counted, len(c.apiCalls))
				}
			case "referenced":
				if result.Offered != all || kept+counted != all || kept == 0 || counted == 0 {
					t.Errorf("offered %d, kept %d, counted %d; want both nonzero and summing to %d", result.Offered, kept, counted, all)
				}
				if f := finalAPICalls(t, c); sum(f["runtime"])+sum(f["driver"]) != counted {
					t.Errorf("final api_calls sum to %d, finalized %d", sum(f["runtime"])+sum(f["driver"]), counted)
				}
			}
			named := false
			for _, f := range c.failures {
				named = named || (tt.failure != "" && strings.Contains(f, tt.failure))
			}
			if (tt.failure != "") != named {
				t.Errorf("failures %q, want one naming %q", c.failures, tt.failure)
			}
		})
	}
}
