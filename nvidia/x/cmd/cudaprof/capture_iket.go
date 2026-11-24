package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

const (
	iketOutEnv                = "CUDAPROFILE_IKET_OUT"
	iketRequestedNoneProduced = "iket: requested, none produced"
	iketRequestedAllOmitted   = "iket: requested, every sidecar omitted by the capture budget"
)

// extractCaptureIKETArgs extracts -iket / --iket flags appearing before the
// "--" target separator so runCaptureCommand can configure IKET sidecar
// collection without rejecting the flag in parseCaptureArgs.
func extractCaptureIKETArgs(args []string) (filtered []string, spec string, fromFlag bool, err error) {
	filtered = make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			filtered = append(filtered, args[i:]...)
			break
		}
		name, value, hasValue := strings.Cut(arg, "=")
		if name != "-iket" && name != "--iket" {
			filtered = append(filtered, arg)
			continue
		}
		if !hasValue {
			if i+1 >= len(args) || args[i+1] == "--" {
				return nil, "", false, errors.New("capture option -iket requires a non-empty value")
			}
			i++
			value = args[i]
		}
		if value == "" {
			return nil, "", false, errors.New("capture option -iket requires a non-empty value")
		}
		spec = value
		fromFlag = true
	}
	return filtered, spec, fromFlag, nil
}

// configureCaptureIKET propagates -iket or an inherited CUDAPROFILE_IKET_OUT
// into opts so the child process receives CUDAPROFILE_IKET_OUT and the target
// environment stamps its value for writeCapture.
func configureCaptureIKET(opts *captureOptions, flagSpec string, fromFlag bool) {
	if opts == nil {
		return
	}
	if fromFlag {
		base := opts.Env
		if base == nil {
			base = os.Environ()
		}
		opts.Env = setCaptureEnv(base, iketOutEnv, flagSpec)
	}
	eff := flagSpec
	if eff == "" {
		if opts.Env != nil {
			eff = lookupEnv(opts.Env, iketOutEnv)
		} else {
			eff = os.Getenv(iketOutEnv)
		}
	}
	if eff != "" && !slices.Contains(opts.StampEnv, iketOutEnv) {
		opts.StampEnv = append(opts.StampEnv, iketOutEnv)
	}
}

// stampCaptureIKETRequest ensures result carries the requested IKET path/glob
// even if the target did not populate result.Target.Env.
func stampCaptureIKETRequest(result *captureResult, flagSpec string, fromFlag bool) {
	if result == nil {
		return
	}
	eff := flagSpec
	if !fromFlag && eff == "" {
		if result.Target != nil && result.Target.Env != nil {
			eff = result.Target.Env[iketOutEnv]
		}
		if eff == "" {
			eff = os.Getenv(iketOutEnv)
		}
	}
	if eff == "" {
		return
	}
	if result.Target == nil {
		result.Target = &targetEnvironment{}
	}
	if result.Target.Env == nil {
		result.Target.Env = make(map[string]string)
	}
	if result.Target.Env[iketOutEnv] == "" {
		result.Target.Env[iketOutEnv] = eff
	}
}

func captureIKETSpec(result captureResult) string {
	if result.Target != nil && result.Target.Env != nil {
		if v := strings.TrimSpace(result.Target.Env[iketOutEnv]); v != "" {
			return v
		}
	}
	return strings.TrimSpace(os.Getenv(iketOutEnv))
}

// iketCandidate pairs a discovered on-disk IKET sidecar path with any
// (pid, generation, device_id) attribution inferred from its worker directory
// (process-<pid>-<gen>) and filename.
type iketCandidate struct {
	path string
	attr cudaprof.IKETAttribution
}

// iketSidecars returns the IKET sidecars produced by the target or its
// process-generation workers (under result.ScratchDir/process-<pid>-<gen> or
// CUDAPROFILE_IKET_OUT), as attachments for the capture budget to select among
// like any other, and whether IKET collection was explicitly requested.
// Each attachment is named with deterministic (pid, generation, device_id)
// attribution when worker-scoped so TP workers do not collide on one ring/file.
func iketSidecars(result captureResult, taken map[string]bool) (sidecars []captureAttachment, requested bool) {
	spec := captureIKETSpec(result)
	requested = spec != ""
	var candidates []iketCandidate
	seenPaths := make(map[string]bool)
	addCandidate := func(c iketCandidate) {
		clean := filepath.Clean(c.path)
		if seenPaths[clean] {
			return
		}
		seenPaths[clean] = true
		candidates = append(candidates, c)
	}

	if spec != "" {
		if !filepath.IsAbs(spec) && result.Target != nil && result.Target.Dir != "" {
			spec = filepath.Join(result.Target.Dir, spec)
		}
		for _, c := range resolveIKETSidecarCandidates(spec) {
			addCandidate(c)
		}
	}
	if result.ScratchDir != "" {
		for _, c := range listWorkerIKETFiles(result.ScratchDir) {
			addCandidate(c)
		}
	}
	if !requested && len(candidates) == 0 {
		return nil, false
	}
	for _, c := range candidates {
		info, err := os.Lstat(c.path)
		if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() || info.Size() == 0 {
			continue
		}
		base := formatAttributedIKETName(filepath.Base(c.path), c.attr)
		name := uniqueIKETAttachmentName(base, taken)
		taken[name] = true
		sidecars = append(sidecars, captureAttachment{name: name, path: c.path, size: info.Size()})
	}
	return sidecars, requested
}

// formatAttributedIKETName prefixes base with (pid, generation, device_id)
// attribution when the sidecar came from a worker process-generation directory
// so identically named worker sidecars (e.g. all_reduce.iket.json or
// all_reduce.iket.ring) never collide in the capture archive.
func formatAttributedIKETName(base string, attr cudaprof.IKETAttribution) string {
	base = filepath.Base(base)
	if attr.PID == 0 && attr.Generation == 0 {
		return base
	}
	lower := strings.ToLower(base)
	if strings.HasPrefix(lower, "iket-pid-") {
		return base
	}
	var b strings.Builder
	b.WriteString("iket")
	if attr.PID > 0 {
		fmt.Fprintf(&b, "-pid-%d", attr.PID)
	}
	if attr.Generation > 0 {
		fmt.Fprintf(&b, "-gen-%d", attr.Generation)
	}
	if attr.DeviceID >= 0 {
		fmt.Fprintf(&b, "-dev-%d", attr.DeviceID)
	}
	b.WriteByte('-')
	b.WriteString(base)
	return b.String()
}

// iketUnavailable returns why a capture that requested IKET sidecars holds
// none, given how many the target produced, or "" when it holds one.
func iketUnavailable(produced int, attachments map[string][]byte, sidecars []captureAttachment) string {
	for _, a := range sidecars {
		if len(attachments[a.name]) > 0 {
			return ""
		}
	}
	if produced == 0 {
		return iketRequestedNoneProduced
	}
	return iketRequestedAllOmitted
}

func resolveIKETSidecarPaths(spec string) []string {
	cands := resolveIKETSidecarCandidates(spec)
	out := make([]string, 0, len(cands))
	for _, c := range cands {
		out = append(out, c.path)
	}
	return out
}

func resolveIKETSidecarCandidates(spec string) []iketCandidate {
	if strings.ContainsAny(spec, "*?[") {
		matches, err := filepath.Glob(spec)
		if err != nil || len(matches) == 0 {
			return nil
		}
		sort.Strings(matches)
		var out []iketCandidate
		for _, m := range matches {
			info, err := os.Lstat(m)
			if err != nil {
				continue
			}
			if info.IsDir() {
				out = append(out, listIKETCandidatesInDir(m)...)
			} else if info.Mode().IsRegular() {
				out = append(out, iketCandidate{path: m, attr: cudaprof.ParseIKETAttribution(m)})
			}
		}
		return out
	}
	info, err := os.Lstat(spec)
	if err != nil {
		return nil
	}
	if info.IsDir() {
		return listIKETCandidatesInDir(spec)
	}
	if info.Mode().IsRegular() {
		return []iketCandidate{{path: spec, attr: cudaprof.ParseIKETAttribution(spec)}}
	}
	return nil
}

func isIKETSidecarFileName(name string) bool {
	lower := strings.ToLower(name)
	return strings.HasSuffix(lower, ".iket.json") ||
		strings.HasSuffix(lower, ".trace.json") ||
		strings.HasSuffix(lower, ".iket_dag.json") ||
		strings.HasSuffix(lower, ".iket.dag.json") ||
		strings.HasSuffix(lower, ".iket.ring") ||
		strings.HasSuffix(lower, ".iket.bin") ||
		lower == "iket.trace.json" ||
		lower == "iket_trace.json" ||
		lower == "iket.dag.json" ||
		lower == "iket_dag.json" ||
		lower == "iket.ring" ||
		lower == "iket.bin"
}

func listIKETCandidatesInDir(dir string) []iketCandidate {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []iketCandidate
	for _, entry := range entries {
		name := entry.Name()
		full := filepath.Join(dir, name)
		if entry.IsDir() {
			if strings.HasPrefix(name, "process-") {
				out = append(out, listWorkerDirIKETFiles(full, name)...)
			}
			continue
		}
		if isIKETSidecarFileName(name) {
			out = append(out, iketCandidate{path: full, attr: cudaprof.ParseIKETAttribution(full)})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].path < out[j].path })
	return out
}

// listWorkerIKETFiles scans process-<pid>-<gen>/ subdirectories under root for
// per-worker IKET trace and ring-buffer sidecars.
func listWorkerIKETFiles(root string) []iketCandidate {
	entries, err := os.ReadDir(root)
	if err != nil {
		return nil
	}
	var out []iketCandidate
	for _, entry := range entries {
		if !entry.IsDir() || !strings.HasPrefix(entry.Name(), "process-") {
			continue
		}
		out = append(out, listWorkerDirIKETFiles(filepath.Join(root, entry.Name()), entry.Name())...)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].path < out[j].path })
	return out
}

func listWorkerDirIKETFiles(workerDir, dirBase string) []iketCandidate {
	entries, err := os.ReadDir(workerDir)
	if err != nil {
		return nil
	}
	var out []iketCandidate
	for _, entry := range entries {
		if entry.IsDir() || !isIKETSidecarFileName(entry.Name()) {
			continue
		}
		full := filepath.Join(workerDir, entry.Name())
		// Parse attribution from "<dirBase>/<file>" so process-<pid>-<gen>
		// supplies (pid, generation) and the filename can supply device_id.
		attr := cudaprof.ParseIKETAttribution(filepath.Join(dirBase, entry.Name()))
		out = append(out, iketCandidate{path: full, attr: attr})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].path < out[j].path })
	return out
}

func listIKETFilesInDir(dir string) []string {
	cands := listIKETCandidatesInDir(dir)
	out := make([]string, 0, len(cands))
	for _, c := range cands {
		out = append(out, c.path)
	}
	return out
}

func uniqueIKETAttachmentName(base string, existing map[string]bool) string {
	base = filepath.Base(base)
	if base == "" || base == "." || base == ".." ||
		strings.EqualFold(base, "gpu.pprof") ||
		strings.EqualFold(base, "capture.pprof") ||
		strings.EqualFold(base, "manifest.json") {
		base = "iket.trace.json"
	}
	if !existing[base] {
		return base
	}
	suffix := filepath.Ext(base)
	stem := strings.TrimSuffix(base, suffix)
	for _, compound := range []string{".iket.json", ".iket_dag.json", ".iket.dag.json", ".iket.ring", ".iket.bin", ".trace.json", ".dag.json"} {
		if strings.HasSuffix(strings.ToLower(base), compound) {
			suffix = base[len(base)-len(compound):]
			stem = base[:len(base)-len(compound)]
			break
		}
	}
	for i := 2; ; i++ {
		candidate := fmt.Sprintf("%s-%d%s", stem, i, suffix)
		if !existing[candidate] {
			return candidate
		}
	}
}
