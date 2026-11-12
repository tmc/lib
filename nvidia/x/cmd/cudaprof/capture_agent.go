package main

import (
	"os"
	"path/filepath"
	"strings"
)

// The agent is C, links against the CUDA toolkit's CUPTI, and is built
// where a toolkit is present rather than by go build. The script installs
// it where go install puts binaries, which is where findAgent looks.
//
//go:generate sh ../../../internal/cudainject/native/build_agent.sh

// agentName is the injected CUPTI agent's file name, as
// internal/cudainject's generate directive builds it.
const agentName = "cupti_agent.so"

// agentCandidates returns the paths searched for the injected agent, in
// search order: beside the command, then where go install puts binaries,
// which is $GOBIN, the bin directory of each $GOPATH entry, and, when
// GOPATH is unset, $HOME/go/bin. A directory that is not known, such as
// an empty exeDir or an empty GOPATH entry, contributes no path.
func agentCandidates(exeDir string, getenv func(string) string) []string {
	dirs := []string{exeDir}
	if bin := getenv("GOBIN"); bin != "" {
		dirs = append(dirs, bin)
	}
	for _, p := range filepath.SplitList(getenv("GOPATH")) {
		if p != "" {
			dirs = append(dirs, filepath.Join(p, "bin"))
		}
	}
	// The default GOPATH is only a default: a GOPATH that is set has
	// already been added, and one that is not means the toolchain would
	// have installed into the home directory.
	if getenv("GOPATH") == "" {
		if home := getenv("HOME"); home != "" {
			dirs = append(dirs, filepath.Join(home, "go", "bin"))
		}
	}
	var paths []string
	for _, dir := range dirs {
		if dir != "" {
			paths = append(paths, filepath.Join(dir, agentName))
		}
	}
	return paths
}

// findAgent looks for the injected agent beside the command and then where
// go install puts binaries, so an agent built by internal/cudainject and
// copied next to the rest of a toolchain is found without naming its path.
// It returns an empty string when no candidate exists, which leaves the
// capture to report that nothing was injected.
func findAgent(exeDir string, getenv func(string) string) string {
	for _, path := range agentCandidates(exeDir, getenv) {
		if fi, err := os.Stat(path); err == nil && !fi.IsDir() {
			return path
		}
	}
	return ""
}

// noAgent is what every command that needed an agent and has none says
// first; missingAgent adds where it looked.
const noAgent = "no injection library configured (specify --inject /path/to/agent.so, CUDAPROF_INJECT or CUDAPROF_AGENT, or pass --no-inject to run uninstrumented)"

// missingAgent is the report that nothing was injected: the refusal, then
// each path the default search tried and how to get an agent. searched is
// nil when no search was made.
func missingAgent(searched []string) string { return noAgent + agentSearchNote(searched) }

// agentSearchNote returns the lines a capture appends to its report that
// nothing was injected: each path a failed search tried, in order, and how
// to get an agent. It returns an empty string when no search was made,
// which is when the agent was named or injection was turned off.
func agentSearchNote(searched []string) string {
	if len(searched) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("\n\tsearched for " + agentName + " in order:")
	for _, path := range searched {
		b.WriteString("\n\t\t" + path)
	}
	b.WriteString("\n\tbuild one with: cudaprof agent -build -o NEW_DIR, then pass --inject NEW_DIR/" + agentName + " or copy it beside the cudaprof binary")
	return b.String()
}
