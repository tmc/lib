package cudaprof

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"sort"
)

// MaxBytes bounds a retained receipt or binding manifest.
const MaxBytes = 1 << 20

// Attachment is the original observer receipt attachment name.
const Attachment = "gpu-isolation-v1.json"

// Process identifies one process generation on a host.
type Process struct {
	Host  string `json:"host"`
	PID   int    `json:"pid"`
	Start string `json:"start"`
}

// Window bounds observations on the named clock, in nanoseconds.
type IsolationWindow struct {
	Domain      string `json:"domain"`
	Start       int64  `json:"start"`
	End         int64  `json:"end"`
	Uncertainty int64  `json:"uncertainty_ns"`
}

// Binding is capture identity obtained independently of its observer.
type Binding struct {
	Scope           string          `json:"scope,omitempty"`
	Session         string          `json:"session"`
	Process         Process         `json:"process"`
	GPUs            []string        `json:"gpu_uuids"`
	Window          IsolationWindow `json:"window"`
	CompletionKnown bool            `json:"completion_known"`
}

// Lock is supporting ownership context, not proof of device isolation.
type Lock struct {
	Owner  Process         `json:"owner"`
	Token  string          `json:"token"`
	Window IsolationWindow `json:"window"`
}

// Observation retains sampled residency and its host query interval.
type IsolationObservation struct {
	QueryWindow      *IsolationWindow `json:"query_window,omitempty"`
	Process          Process          `json:"process"`
	GPU              string           `json:"gpu_uuid"`
	First            int64            `json:"first"`
	Last             int64            `json:"last"`
	ResidentBytes    uint64           `json:"resident_bytes"`
	Executable       string           `json:"executable,omitempty"`
	ExecutableSHA256 string           `json:"executable_sha256,omitempty"`
	ActiveKernel     bool             `json:"active_kernel,omitempty"`
}

// DeviceCoverage describes sampled coverage of one physical GPU.
type DeviceCoverage struct {
	GPU     string `json:"gpu_uuid"`
	Samples int    `json:"samples"`
	First   int64  `json:"first"`
	Last    int64  `json:"last"`
	MaxGap  int64  `json:"max_gap_ns"`
}

// Receipt is versioned local observer evidence.
type IsolationReceipt struct {
	Devices           []DeviceCoverage       `json:"devices"`
	Version           int                    `json:"version"`
	Observer          string                 `json:"observer"`
	ObserverVersion   string                 `json:"observer_version"`
	Method            string                 `json:"method"`
	Producer          string                 `json:"producer"`
	Binding           Binding                `json:"binding"`
	Window            IsolationWindow        `json:"window"`
	Lock              *Lock                  `json:"lock,omitempty"`
	OwnershipMethod   string                 `json:"ownership_method"`
	OwnershipResolved bool                   `json:"ownership_resolved"`
	RequestedInterval int64                  `json:"requested_interval_ns"`
	ObservedInterval  int64                  `json:"observed_interval_ns"`
	Samples           int                    `json:"samples"`
	BoundarySamples   bool                   `json:"boundary_samples"`
	Gaps              []IsolationWindow      `json:"gaps,omitempty"`
	Outside           []IsolationObservation `json:"outside,omitempty"`
	Errors            []string               `json:"errors,omitempty"`
}

// Result reports isolation separately from other qualification gates.
type Result struct {
	Version int               `json:"version"`
	State   string            `json:"state"`
	Reasons []string          `json:"reasons"`
	SHA256  string            `json:"source_sha256,omitempty"`
	Receipt *IsolationReceipt `json:"receipt,omitempty"`
	Limits  string            `json:"limits"`

	// Cotenants is what the receipt shows of other compute processes on
	// the capture's GPUs. It is derived from the same observations as
	// State, but a "clear" State also needs the completion boundary, which
	// co-tenancy within the window does not.
	Cotenants Cotenants `json:"cotenants"`
}

// Co-tenancy states. Unknown is never read as none.
const (
	CotenantsPresent = "present" // at least one foreign process was observed
	CotenantsNone    = "none"    // the observer could see and saw none
	CotenantsUnknown = "unknown" // the observer could not tell
)

// Cotenants lists the foreign compute processes resident on a capture's GPUs
// during its window. Without MPS such a process time-slices with the
// capture's target, which records the slices as idle.
//
// State is [CotenantsPresent], [CotenantsNone] or [CotenantsUnknown].
// Reasons says what the observer could not see: why the state is unknown,
// or why a present list may be incomplete. None means none was sampled;
// residency shorter than the sampling interval can still be missed.
type Cotenants struct {
	State string `json:"state"`
	// Window is the capture window searched.
	Window    IsolationWindow `json:"window"`
	Processes []Cotenant      `json:"processes,omitempty"`
	Reasons   []string        `json:"reasons,omitempty"`
}

// Cotenant is one foreign process generation resident on one GPU.
// First and Last are its first and last sampled residency on the window's
// clock. Residency between samples is inferred; residency before First or
// after Last was not observed.
type Cotenant struct {
	Process       Process `json:"process"`
	GPU           string  `json:"gpu_uuid"`
	First         int64   `json:"first"`
	Last          int64   `json:"last"`
	Samples       int     `json:"samples"`
	ResidentBytes uint64  `json:"max_resident_bytes"`
	Executable    string  `json:"executable,omitempty"`
	ActiveKernel  bool    `json:"active_kernel,omitempty"`
}

// Overlapping returns the co-tenants whose sampled residency overlaps the
// interval [start, end] on c.Window's clock.
func (c Cotenants) Overlapping(start, end int64) []Cotenant {
	var out []Cotenant
	for _, p := range c.Processes {
		if p.First <= end && p.Last >= start {
			out = append(out, p)
		}
	}
	return out
}

func (c *Cotenant) add(o IsolationObservation) {
	c.First = min(c.First, o.First)
	c.Last = max(c.Last, o.Last)
	c.Samples++
	c.ResidentBytes = max(c.ResidentBytes, o.ResidentBytes)
	c.ActiveKernel = c.ActiveKernel || o.ActiveKernel
	if c.Executable == "" {
		c.Executable = o.Executable
	}
}

func newCotenants(window IsolationWindow, seen map[string]*Cotenant, blind []string) Cotenants {
	out := Cotenants{State: CotenantsNone, Window: window, Reasons: blind}
	for _, c := range seen {
		out.Processes = append(out.Processes, *c)
	}
	sort.Slice(out.Processes, func(i, j int) bool {
		a, b := out.Processes[i], out.Processes[j]
		if a.First != b.First {
			return a.First < b.First
		}
		if a.Process.PID != b.Process.PID {
			return a.Process.PID < b.Process.PID
		}
		if a.GPU != b.GPU {
			return a.GPU < b.GPU
		}
		return a.Process.Start < b.Process.Start
	})
	switch {
	case len(out.Processes) > 0:
		out.State = CotenantsPresent
	case len(blind) > 0:
		out.State = CotenantsUnknown
	}
	return out
}

// Read reads exactly one bounded v1 receipt and hashes the bytes parsed.
func ReadIsolation(r io.Reader) (*IsolationReceipt, string, error) {
	b, err := io.ReadAll(io.LimitReader(r, MaxBytes+1))
	if err != nil {
		return nil, "", fmt.Errorf("read isolation receipt: %w", err)
	}
	if len(b) > MaxBytes {
		return nil, "", fmt.Errorf("isolation receipt exceeds %d bytes", MaxBytes)
	}
	hash := sha256.Sum256(b)
	digest := hex.EncodeToString(hash[:])
	if err := uniqueJSON(b); err != nil {
		return nil, digest, err
	}
	var receipt IsolationReceipt
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if err := d.Decode(&receipt); err != nil {
		return nil, digest, fmt.Errorf("decode isolation receipt: %w", err)
	}
	var extra any
	if err := d.Decode(&extra); err != io.EOF {
		return nil, digest, fmt.Errorf("isolation receipt contains trailing data")
	}
	if receipt.Version != 1 {
		return nil, digest, fmt.Errorf("unsupported isolation schema %d", receipt.Version)
	}
	return &receipt, digest, nil
}

// Evaluate binds a receipt to independently obtained capture identity. Missing
// evidence stays unchecked. Supported outside observations outrank errors.
// The result's Cotenants lists those observations by process.
func Evaluate(r *IsolationReceipt, digest string, want Binding) (out Result) {
	out = Result{Version: 1, State: "unchecked", SHA256: digest, Receipt: r, Reasons: []string{}, Limits: "sampled observations may miss brief activity; residency does not quantify timing impact; local observer evidence is not cryptographic attestation"}
	// note records a reason that leaves the observer able to see other
	// processes; reason records one that does not, and so also withholds
	// any claim that none were resident.
	var blind []string
	note := func(s string) { out.Reasons = append(out.Reasons, s) }
	reason := func(s string) {
		note(s)
		blind = append(blind, s)
	}
	cotenants := map[string]*Cotenant{}
	defer func() { out.Cotenants = newCotenants(want.Window, cotenants, blind) }()
	if r == nil {
		reason("no bound observation receipt")
		return out
	}
	bound := r.Binding.Session != "" && r.Binding.Session == want.Session && r.Binding.Process == want.Process && want.Process.PID > 0 && want.Process.Host != "" && want.Process.Start != ""
	if !bound {
		reason("capture session or process generation is unbound")
	}
	devices := sameDevices(r.Binding.GPUs, want.GPUs)
	if !devices {
		reason("physical GPU identities are unavailable or mismatched")
	}
	clock := want.Window.Domain == "CLOCK_MONOTONIC" && want.Window.Start >= 0 && want.Window.Domain == r.Window.Domain && want.Window.Domain == r.Binding.Window.Domain && want.Window.Start <= want.Window.End
	if !clock {
		reason("capture and observer clocks are unbound")
	}
	window := r.Binding.Window == want.Window && r.Binding.Scope == want.Scope
	if !window {
		reason("capture window identity mismatch")
	}
	supportedMethod := r.Method == "nvml-process-residency" || r.Method == "nvidia-smi-compute-residency"
	observed := map[string]bool{}
	if bound && devices && clock && window && supportedMethod {
		for _, o := range r.Outside {
			if o.Process.PID <= 0 || o.Process.Start == "" || o.Process.Host != want.Process.Host {
				reason("outside process generation or host unavailable")
				continue
			}
			if o.QueryWindow != nil {
				q := o.QueryWindow
				if q.Domain != want.Window.Domain || q.Start > q.End {
					reason("outside observation query clock unavailable")
					continue
				}
				if q.Start < want.Window.Start || q.End > want.Window.End {
					if q.End >= want.Window.Start && q.Start <= want.Window.End {
						reason("outside observation overlaps capture boundary with query uncertainty")
					}
					continue
				}
			}
			if isolationContains(want.GPUs, o.GPU) && o.First <= o.Last && o.Last >= want.Window.Start && o.First <= want.Window.End {
				out.State = "contaminated"
				key := fmt.Sprintf("%s:%d:%s:%s", o.Process.Host, o.Process.PID, o.Process.Start, o.GPU)
				if c := cotenants[key]; c != nil {
					c.add(o)
				} else {
					cotenants[key] = &Cotenant{Process: o.Process, GPU: o.GPU, First: o.First, Last: o.Last, Samples: 1, ResidentBytes: o.ResidentBytes, Executable: o.Executable, ActiveKernel: o.ActiveKernel}
				}
				if observed[key] {
					continue
				}
				observed[key] = true
				note(fmt.Sprintf("outside process %d observed on %s; timing impact unknown", o.Process.PID, o.GPU))
			}
		}
	}
	if r.Version != 1 {
		reason("unsupported receipt version")
	}
	if r.Observer == "" || r.ObserverVersion == "" || (r.Method != "nvml-process-residency" && r.Method != "nvidia-smi-compute-residency") {
		reason("observer identity or method unavailable")
	}
	if !r.OwnershipResolved || r.OwnershipMethod != "live-process-generation-ancestry" {
		reason("ownership ancestry unresolved or unsupported")
	}
	if !want.CompletionKnown || !r.Binding.CompletionKnown {
		// Residency after the window is not co-tenancy within it.
		note("final relevant GPU completion boundary unknown")
	}
	for _, gpu := range want.GPUs {
		var found *DeviceCoverage
		for i := range r.Devices {
			if r.Devices[i].GPU == gpu {
				if found != nil {
					reason("duplicate device coverage")
					break
				}
				found = &r.Devices[i]
			}
		}
		if found == nil || found.Samples < 2 || found.First > want.Window.Start || found.Last < want.Window.End || found.MaxGap <= 0 || found.MaxGap > r.ObservedInterval {
			reason("physical GPU sampling coverage unavailable: " + gpu)
		}
	}
	if r.Samples < 2 || !r.BoundarySamples || r.RequestedInterval <= 0 || r.ObservedInterval <= 0 {
		reason("continuous sampled window coverage unavailable")
	}
	if r.Window.Uncertainty != 0 || want.Window.Uncertainty != 0 || r.Window.Start > want.Window.Start || r.Window.End < want.Window.End {
		reason("observer does not cover capture boundaries and uncertainty")
	}
	if len(r.Gaps) > 0 {
		reason("observer coverage gaps retained")
	}
	for _, e := range r.Errors {
		reason("observer error: " + e)
	}
	if len(out.Reasons) == 0 {
		out.State = "clear"
		note("sampled clear")
	}
	return out
}

// Require applies the common qualification policy without changing evidence.
func Require(r Result, clear bool) error {
	if r.State == "contaminated" || clear && r.State != "clear" {
		return fmt.Errorf("gpu isolation: %s", r.State)
	}
	return nil
}
func isolationContains(a []string, s string) bool {
	for _, v := range a {
		if v == s {
			return true
		}
	}
	return false
}
func sameDevices(a, b []string) bool {
	if len(a) == 0 || len(a) != len(b) {
		return false
	}
	a = append([]string(nil), a...)
	b = append([]string(nil), b...)
	sort.Strings(a)
	sort.Strings(b)
	for i := range a {
		if a[i] == "" || a[i] != b[i] || i > 0 && a[i] == a[i-1] {
			return false
		}
	}
	return true
}

func uniqueJSON(b []byte) error {
	d := json.NewDecoder(bytes.NewReader(b))
	var value func() error
	value = func() error {
		token, err := d.Token()
		if err != nil {
			return err
		}
		delim, ok := token.(json.Delim)
		if !ok {
			return nil
		}
		switch delim {
		case '{':
			seen := map[string]bool{}
			for d.More() {
				key, err := d.Token()
				if err != nil {
					return err
				}
				name, ok := key.(string)
				if !ok || seen[name] {
					return fmt.Errorf("duplicate isolation JSON key %q", name)
				}
				seen[name] = true
				if err := value(); err != nil {
					return err
				}
			}
		case '[':
			for d.More() {
				if err := value(); err != nil {
					return err
				}
			}
		default:
			return fmt.Errorf("invalid isolation JSON delimiter")
		}
		_, err = d.Token()
		return err
	}
	if err := value(); err != nil {
		return fmt.Errorf("validate isolation JSON: %w", err)
	}
	if _, err := d.Token(); err != io.EOF {
		return fmt.Errorf("isolation receipt contains trailing data")
	}
	return nil
}
