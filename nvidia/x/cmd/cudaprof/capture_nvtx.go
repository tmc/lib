package main

import (
	"debug/elf"
	"debug/macho"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
)

// nvtxInjectionEnv is the variable NVTX reads, once, at a process's first
// NVTX call, to find the library that implements the calls. Unset, every
// NVTX call in the target is a no-op and the target is not told.
const nvtxInjectionEnv = "NVTX_INJECTION64_PATH"

// nvtxInitSymbol is the entry point NVTX calls in the library
// NVTX_INJECTION64_PATH names. The agent exports it and hands NVTX to the
// libcupti it loaded, as CUPTI's guide ("Initialization to Receive NVTX
// Callbacks or Activity Records", for a CUPTI-based profiling library)
// says a profiling library does.
const nvtxInitSymbol = "InitializeInjectionNvtx2"

// An nvtxInjection says whether the target's NVTX ranges reach the agent.
//
// State is "armed" when NVTX_INJECTION64_PATH names the agent, which
// initializes NVTX with its own libcupti, and "unavailable" otherwise,
// with Reason saying why. Path is the value the target was given.
//
// The launchers pin the variable, as they pin a native switch (see
// nativeKnobs): Inherited is the value the caller's environment held,
// which never reaches the target. An inherited path naming another
// library, such as a libcupti found under /usr/local/cuda when the agent
// loaded a pip wheel's, is loaded as a separate NVTX implementation, and
// the agent's CUPTI then sees no range while its capability record still
// says nvtx_markers.
//
// Source is "launcher", the launcher's account before the run, or
// "agent", the agent's own report (see checkNVTXInjection), which
// replaces the launcher's once a capture has it.
type nvtxInjection struct {
	State     string `json:"state"`
	Path      string `json:"path,omitempty"`
	Inherited string `json:"inherited,omitempty"`
	Source    string `json:"source"`
	Reason    string `json:"reason,omitempty"`
}

const (
	nvtxArmed       = "armed"
	nvtxUnavailable = "unavailable"
)

// String is the one-line form the launchers log.
func (n nvtxInjection) String() string {
	if n.State == nvtxArmed {
		return "nvtx: armed: " + n.Path
	}
	return "nvtx: unavailable: " + n.Reason
}

// armNVTXInjection pins NVTX_INJECTION64_PATH in env to agent, the
// injection library, when it exports InitializeInjectionNvtx2. NVTX then
// loads the agent, the same object LD_PRELOAD or the driver loads, and the
// agent initializes NVTX with whichever libcupti the dynamic loader gave
// it, wherever that lives; nothing here has to find CUPTI. An agent that
// does not export the entry point, one built before it did, leaves the
// variable unset: NVTX would load it, find nothing to call and stay a
// no-op without saying so.
func armNVTXInjection(env []string, agent string) ([]string, nvtxInjection) {
	n := nvtxInjection{State: nvtxUnavailable, Source: "launcher"}
	n.Inherited = lookupEnv(env, nvtxInjectionEnv)
	env = unsetCaptureEnv(env, nvtxInjectionEnv)
	path, err := filepath.Abs(agent)
	if err != nil {
		n.Reason = fmt.Sprintf("agent path: %v", err)
		return env, n
	}
	ok, err := exportsSymbol(path, nvtxInitSymbol)
	switch {
	case err != nil:
		n.Reason = err.Error()
		return env, n
	case !ok:
		n.Reason = fmt.Sprintf("%s does not export %s", path, nvtxInitSymbol)
		return env, n
	}
	n.State, n.Path = nvtxArmed, path
	return setCaptureEnv(env, nvtxInjectionEnv, path), n
}

// exportsSymbol reports whether the ELF or Mach-O file at path defines
// the dynamic symbol name, without loading it.
func exportsSymbol(path, name string) (bool, error) {
	if f, err := elf.Open(path); err == nil {
		defer f.Close()
		syms, err := f.DynamicSymbols()
		if err != nil {
			return false, fmt.Errorf("%s: dynamic symbols: %v", path, err)
		}
		for _, s := range syms {
			if s.Name == name && s.Section != elf.SHN_UNDEF && elf.ST_BIND(s.Info) != elf.STB_LOCAL {
				return true, nil
			}
		}
		return false, nil
	}
	if f, err := macho.Open(path); err == nil {
		defer f.Close()
		if f.Symtab != nil {
			for _, s := range f.Symtab.Syms {
				// N_EXT and a section: an external definition.
				if s.Name == "_"+name && s.Type&0x01 != 0 && s.Sect != 0 {
					return true, nil
				}
			}
		}
		return false, nil
	}
	return false, fmt.Errorf("%s: not an ELF or Mach-O file", path)
}

// checkNVTXInjection replaces the launcher's account with the agent's,
// read from its capability record. nvtx_injection is the agent's
// comparison of the NVTX_INJECTION64_PATH it was started with against
// itself and the libcupti it loaded, so it covers what the launcher cannot
// see: a target or wrapper that changed the variable. Without
// nvtx_markers the agent never enabled marker activity, and nothing is
// collected however NVTX is injected. A capability record without
// nvtx_injection, from an older agent, leaves the launcher's account.
func checkNVTXInjection(n *nvtxInjection, capability json.RawMessage) *nvtxInjection {
	if n == nil || len(capability) == 0 {
		return n
	}
	var c struct {
		Markers   *bool  `json:"nvtx_markers"`
		Injection string `json:"nvtx_injection"`
		Library   string `json:"library"`
	}
	if json.Unmarshal(capability, &c) != nil || c.Injection == "" {
		return n
	}
	got := *n
	got.Source = "agent"
	switch {
	case c.Markers != nil && !*c.Markers:
		got.State, got.Reason = nvtxUnavailable, "agent reports nvtx_markers false: marker activity is not enabled"
	case c.Injection == nvtxArmed:
		got.State, got.Reason = nvtxArmed, ""
	default:
		got.State = nvtxUnavailable
		got.Reason = fmt.Sprintf("agent reports nvtx_injection %q: NVTX_INJECTION64_PATH names neither the agent nor its libcupti, %s", c.Injection, c.Library)
	}
	return &got
}

func unsetCaptureEnv(env []string, key string) []string {
	prefix := key + "="
	out := env[:0]
	for _, item := range env {
		if !strings.HasPrefix(item, prefix) {
			out = append(out, item)
		}
	}
	return out
}
