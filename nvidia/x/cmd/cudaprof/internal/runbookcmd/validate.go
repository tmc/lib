package runbookcmd

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/sys"
)

// A check is one line of validate's report. Err nil means it passed.
type check struct {
	name string
	err  error
}

type validateConfig struct {
	bundle     string
	results    string
	allowDirty bool
}

// validate checks a bundle and, if c.results is set, its results.
func validate(c validateConfig) []check {
	var checks []check
	add := func(name string, err error) { checks = append(checks, check{name, err}) }

	if real, err := filepath.EvalSymlinks(c.bundle); err == nil {
		c.bundle = real
	}
	hash, err := verifyManifest(c.bundle)
	add("bundle manifest", err)
	var info BundleInfo
	err = readJSON(filepath.Join(c.bundle, "bundle.json"), &info)
	if err == nil && len(info.Commit) < 12 {
		err = fmt.Errorf("no commit")
	}
	if err == nil && !strings.Contains(filepath.Base(c.bundle), info.Commit[:12]) {
		err = fmt.Errorf("directory name does not carry commit %s", info.Commit[:12])
	}
	if err == nil && info.Dirty && !c.allowDirty {
		err = fmt.Errorf("built from a dirty tree at %s", info.Commit[:12])
	}
	add("bundle commit", err)
	if err != nil && info.Commit == "" {
		return checks
	}
	add("bundle layout", checkLayout(c.bundle))
	steps, err := loadSteps(c.bundle)
	if err == nil && !slices.Equal(stepNames(steps), info.Steps) {
		err = fmt.Errorf("steps/ holds %v, bundle.json lists %v", stepNames(steps), info.Steps)
	}
	add("bundle steps", err)
	add("bundle binaries", checkBinaries(c.bundle, &info))
	if info.Weights {
		var w WeightsManifest
		err := readJSON(filepath.Join(c.bundle, "weights.json"), &w)
		if err == nil {
			err = w.check()
		}
		add("bundle weights manifest", err)
	}
	if c.results == "" {
		return checks
	}

	var res Results
	err = readJSON(filepath.Join(c.results, "bundle.json"), &res)
	switch {
	case err != nil:
	case res.Commit != info.Commit:
		err = fmt.Errorf("commit %.12s, bundle %.12s", res.Commit, info.Commit)
	case res.ManifestSHA256 != hash:
		err = fmt.Errorf("manifest hash %.12s, bundle %.12s", res.ManifestSHA256, hash)
	case !slices.Equal(res.Steps, info.Steps):
		err = fmt.Errorf("steps %v, bundle %v", res.Steps, info.Steps)
	case res.Finished == "":
		err = fmt.Errorf("run did not finish")
	}
	add("results commit", err)

	byName := make(map[string]Status)
	var bad []string
	for _, st := range steps {
		var s Status
		if err := readJSON(filepath.Join(c.results, "steps", st.Name, "status.json"), &s); err != nil {
			bad = append(bad, st.Name+": no status.json")
			continue
		}
		switch {
		case s.Step != st.Name:
			bad = append(bad, st.Name+": status names "+s.Step)
		case !slices.Contains(statuses, s.Status):
			bad = append(bad, fmt.Sprintf("%s: status %q", st.Name, s.Status))
		case s.Status != pass && s.Reason == "":
			bad = append(bad, st.Name+": "+s.Status+" without a reason")
		case s.Commit != info.Commit || s.ManifestSHA256 != hash:
			bad = append(bad, st.Name+": commit or manifest hash differs from the bundle")
		}
		byName[st.Name] = s
	}
	add("results status", joinErrs(bad))

	var summary []Status
	err = readJSON(filepath.Join(c.results, "summary.json"), &summary)
	if err == nil {
		bad = nil
		if len(summary) != len(steps) {
			bad = append(bad, fmt.Sprintf("%d rows for %d steps", len(summary), len(steps)))
		}
		for i, row := range summary {
			if i >= len(steps) || row.Step != steps[i].Name {
				bad = append(bad, fmt.Sprintf("row %d is %s", i, row.Step))
			} else if s, ok := byName[row.Step]; ok && s.Status != row.Status {
				bad = append(bad, fmt.Sprintf("%s: summary %s, status.json %s", row.Step, row.Status, s.Status))
			}
		}
		err = joinErrs(bad)
	}
	add("results summary", err)

	bad = nil
	for _, st := range steps {
		if byName[st.Name].Status != pass {
			continue
		}
		for _, o := range st.Outputs {
			file := filepath.Join(c.results, "steps", st.Name, filepath.FromSlash(o.Path))
			if err := checkOutput(file, o.Schema); err != nil {
				bad = append(bad, fmt.Sprintf("%s: %s: %v", st.Name, path.Clean(o.Path), err))
			}
		}
	}
	add("results outputs", joinErrs(bad))

	var red Redaction
	err = readJSON(filepath.Join(c.results, "redaction.json"), &red)
	if err == nil && red.Verdict != "pass" {
		err = fmt.Errorf("verdict %q with %d hits", red.Verdict, len(red.Hits))
	}
	add("results redaction verdict", err)
	hits, _, err := sys.NewRedactor(nil, nil, nil).ScanTree(c.results)
	if err == nil && len(hits) > 0 {
		var s []string
		for _, h := range hits {
			s = append(s, fmt.Sprintf("%s: %d %s", h.File, h.Count, h.Class))
		}
		err = joinErrs(s)
	}
	add("results redaction scan", err)
	return checks
}

func stepNames(steps []Step) []string {
	var names []string
	for _, s := range steps {
		names = append(names, s.Name)
	}
	return names
}

func joinErrs(s []string) error {
	if len(s) == 0 {
		return nil
	}
	return fmt.Errorf("%s", strings.Join(s, "; "))
}

func checkLayout(bundle string) error {
	var bad []string
	for _, f := range []string{"README.txt", "run.sh", manifestName} {
		if fi, err := os.Stat(filepath.Join(bundle, f)); err != nil || !fi.Mode().IsRegular() {
			bad = append(bad, f+" missing")
		}
	}
	if data, err := os.ReadFile(filepath.Join(bundle, "run.sh")); err == nil && string(data) != runSh {
		bad = append(bad, "run.sh differs from this runbook's")
	}
	return joinErrs(bad)
}

// checkBinaries checks that every platform has a runbook binary, that each
// binary matches what pack recorded, and that linux binaries need nothing
// but the system C library.
func checkBinaries(bundle string, info *BundleInfo) error {
	var bad []string
	for _, p := range info.Platforms {
		rel := "bin/" + strings.ReplaceAll(p, "/", "-") + "/runbook"
		if !slices.ContainsFunc(info.Binaries, func(b Binary) bool { return b.Path == rel }) {
			bad = append(bad, rel+" missing")
		}
	}
	for _, want := range info.Binaries {
		got, err := inspectBinary(filepath.Join(bundle, filepath.FromSlash(want.Path)))
		if err != nil {
			bad = append(bad, fmt.Sprintf("%s: %v", want.Path, err))
			continue
		}
		if got.Format != want.Format || got.Arch != want.Arch {
			bad = append(bad, fmt.Sprintf("%s: %s %s, recorded %s %s", want.Path, got.Format, got.Arch, want.Format, want.Arch))
		}
		got.Path = want.Path
		if err := got.checkLinkage(); err != nil {
			bad = append(bad, err.Error())
		}
	}
	return joinErrs(bad)
}
