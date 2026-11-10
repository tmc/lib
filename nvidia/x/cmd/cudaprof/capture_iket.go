package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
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

// iketSidecars returns the IKET sidecars the target was asked to write, as
// attachments for the capture budget to select among like any other, and
// whether any were requested. Each is named apart from the names in taken,
// which it extends.
func iketSidecars(result captureResult, taken map[string]bool) (sidecars []captureAttachment, requested bool) {
	spec := captureIKETSpec(result)
	if spec == "" {
		return nil, false
	}
	if !filepath.IsAbs(spec) && result.Target != nil && result.Target.Dir != "" {
		spec = filepath.Join(result.Target.Dir, spec)
	}
	for _, p := range resolveIKETSidecarPaths(spec) {
		info, err := os.Lstat(p)
		if err != nil || info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() || info.Size() == 0 {
			continue
		}
		name := uniqueIKETAttachmentName(filepath.Base(p), taken)
		taken[name] = true
		sidecars = append(sidecars, captureAttachment{name: name, path: p, size: info.Size()})
	}
	return sidecars, true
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
	if strings.ContainsAny(spec, "*?[") {
		matches, err := filepath.Glob(spec)
		if err != nil || len(matches) == 0 {
			return nil
		}
		sort.Strings(matches)
		var out []string
		for _, m := range matches {
			info, err := os.Lstat(m)
			if err != nil {
				continue
			}
			if info.IsDir() {
				out = append(out, listIKETFilesInDir(m)...)
			} else if info.Mode().IsRegular() {
				out = append(out, m)
			}
		}
		return out
	}
	info, err := os.Lstat(spec)
	if err != nil {
		return nil
	}
	if info.IsDir() {
		return listIKETFilesInDir(spec)
	}
	if info.Mode().IsRegular() {
		return []string{spec}
	}
	return nil
}

func listIKETFilesInDir(dir string) []string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []string
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		lower := strings.ToLower(entry.Name())
		if strings.HasSuffix(lower, ".iket.json") ||
			strings.HasSuffix(lower, ".trace.json") ||
			strings.HasSuffix(lower, ".iket_dag.json") ||
			strings.HasSuffix(lower, ".iket.dag.json") ||
			lower == "iket.trace.json" ||
			lower == "iket_trace.json" ||
			lower == "iket.dag.json" ||
			lower == "iket_dag.json" {
			out = append(out, filepath.Join(dir, entry.Name()))
		}
	}
	sort.Strings(out)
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
	for _, compound := range []string{".iket.json", ".iket_dag.json", ".iket.dag.json", ".trace.json", ".dag.json"} {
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
