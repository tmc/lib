package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func captureProcessIdentity(pid int) cudaprof.Process {
	host, _ := os.Hostname()
	p := cudaprof.Process{Host: host, PID: pid}
	// /proc starttime is generation identity within this host boot. Boot ID
	// prevents a reboot from making an old PID/start pair look current.
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return p
	}
	end := strings.LastIndexByte(string(b), ')')
	if end < 0 {
		return p
	}
	fields := strings.Fields(string(b)[end+1:])
	if len(fields) < 20 {
		return p
	}
	if _, err := strconv.ParseUint(fields[19], 10, 64); err != nil {
		return p
	}
	boot, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	if err != nil {
		return p
	}
	p.Start = strings.TrimSpace(string(boot)) + ":" + fields[19]
	return p
}

func attachCaptureIsolation(result *captureResult, path string) {
	if path == "" && result.Isolation != nil {
		return
	}
	out := cudaprof.Evaluate(nil, "", result.IsolationBinding)
	result.Isolation = &out
	if path == "" {
		return
	}
	f, err := os.Open(path)
	if err != nil {
		withholdIsolation(&out, "observer receipt unavailable: "+err.Error())
		return
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, cudaprof.MaxBytes+1))
	if err != nil || len(raw) > cudaprof.MaxBytes {
		withholdIsolation(&out, "observer receipt unreadable or exceeds size limit")
		return
	}
	result.isolationRaw = raw
	receipt, digest, err := cudaprof.ReadIsolation(bytes.NewReader(raw))
	if err != nil {
		out.SHA256 = digest
		withholdIsolation(&out, err.Error())
		return
	}
	// A profiler stop is not proven final GPU completion; device identity and
	// completion coverage remain unavailable until independently observed.
	out = cudaprof.Evaluate(receipt, digest, result.IsolationBinding)
	result.Isolation = &out
}

// captureIsolation validates retained bytes against separately retained capture
// binding. It never trusts a claimed status disposition alone.
func captureIsolation(cap *cudaprof.Capture) cudaprof.Result {
	var status struct {
		Status struct {
			Binding        cudaprof.Binding `json:"isolation_binding"`
			Isolation      *cudaprof.Result `json:"gpu_isolation"`
			ManifestSHA256 string           `json:"isolation_binding_manifest_sha256"`
		} `json:"status"`
	}
	if err := json.Unmarshal(cap.Files["capture-status.json"], &status); err != nil {
		return cudaprof.Evaluate(nil, "", cudaprof.Binding{})
	}
	if raw := cap.Files[cudaprof.ManifestAttachment]; len(raw) > 0 {
		m, digest, err := cudaprof.ReadManifest(bytes.NewReader(raw))
		result := cudaprof.Evaluate(nil, "", status.Status.Binding)
		if err != nil {
			withholdIsolation(&result, err.Error())
			return result
		}
		if status.Status.ManifestSHA256 != digest {
			withholdIsolation(&result, "isolation binding manifest hash mismatch")
			return result
		}
		result, err = evaluateIsolationManifest(cap, m)
		if err != nil {
			result = cudaprof.Evaluate(nil, "", status.Status.Binding)
			withholdIsolation(&result, err.Error())
			return result
		}
		if status.Status.Isolation != nil && status.Status.Isolation.SHA256 != "" && status.Status.Isolation.SHA256 != result.SHA256 {
			withholdIsolation(&result, "retained observer receipt hash mismatch")
		}
		return result
	}
	raw := cap.Files[cudaprof.Attachment]
	if len(raw) == 0 {
		return cudaprof.Evaluate(nil, "", status.Status.Binding)
	}
	r, digest, err := cudaprof.ReadIsolation(bytes.NewReader(raw))
	out := cudaprof.Evaluate(r, digest, status.Status.Binding)
	if status.Status.Isolation != nil && status.Status.Isolation.SHA256 != "" && status.Status.Isolation.SHA256 != digest {
		withholdIsolation(&out, "retained observer receipt hash mismatch")
		return out
	}
	if err != nil {
		withholdIsolation(&out, err.Error())
	}
	return out
}

// withholdIsolation replaces the evaluation in out with reasons the evidence
// could not be read. What it could not read cannot say who else was
// resident either.
func withholdIsolation(out *cudaprof.Result, reasons ...string) {
	out.State = "unchecked"
	out.Reasons = reasons
	out.Cotenants = cudaprof.Cotenants{State: cudaprof.CotenantsUnknown, Window: out.Cotenants.Window, Reasons: reasons}
}

func printIsolation(w io.Writer, result cudaprof.Result) {
	state := result.State
	if state == "clear" {
		state = "sampled clear"
	}
	if state == "" {
		state = "unchecked"
	}
	fmt.Fprintf(w, "GPU isolation: %s\n", state)
	for _, reason := range result.Reasons {
		fmt.Fprintf(w, "  %s\n", reason)
	}
	if result.State == "clear" {
		fmt.Fprintln(w, "  brief activity between samples cannot be ruled out")
	}
	printCotenants(w, result.Cotenants, false)
}

// printCotenants states which foreign compute processes were resident on the
// capture's GPUs, at offsets from the start of the capture window. It prints
// the reasons the observer was blind only if reasons is set; printIsolation
// has already printed them.
func printCotenants(w io.Writer, c cudaprof.Cotenants, reasons bool) {
	switch c.State {
	case cudaprof.CotenantsPresent:
		fmt.Fprintf(w, "Co-tenants: present, %d foreign compute process(es); without MPS they time-slice with the target, whose idle includes their slices\n", len(c.Processes))
		for _, p := range c.Processes {
			fmt.Fprintf(w, "  pid %d on %s, sampled resident from %s to %s of the capture window (%d samples, up to %d MiB)", p.Process.PID, p.GPU, millis(p.First-c.Window.Start), millis(p.Last-c.Window.Start), p.Samples, p.ResidentBytes>>20)
			if p.Executable != "" {
				fmt.Fprintf(w, " %s", p.Executable)
			}
			fmt.Fprintln(w)
		}
		if len(c.Reasons) > 0 {
			fmt.Fprintln(w, "  the list may be incomplete: the observer could not see everything")
		}
	case cudaprof.CotenantsNone:
		fmt.Fprintln(w, "Co-tenants: none sampled; residency shorter than the sampling interval cannot be ruled out")
	default:
		fmt.Fprintln(w, "Co-tenants: unknown; the observer could not tell whether another process was resident")
	}
	if reasons {
		for _, r := range c.Reasons {
			fmt.Fprintf(w, "  %s\n", r)
		}
	}
}
