package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestCUPTIEvaluatorRefusesForeignImage hands the loaded CUPTI's evaluator
// files it must not evaluate. CUPTI reads a counter image without checking
// it and faulted on the emulated profiler's image, so the test fails by
// crashing if one gets through. It needs CUPTI and no device.
func TestCUPTIEvaluatorRefusesForeignImage(t *testing.T) {
	backend := cuptiMetrics{}
	version, err := backend.Version()
	if err != nil {
		t.Skipf("no CUPTI: %v", err)
	}
	chips, err := backend.Chips()
	if err != nil || len(chips) == 0 {
		t.Skipf("CUPTI lists no chip: %v", err)
	}
	// The chip whose plan faulted on the emulated image, where listed.
	chip := chips[len(chips)-1]
	if slices.Contains(chips, "GB20B") {
		chip = "GB20B"
	}
	names, err := parseMetricsSpec(metricsDefault)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := backend.Plan(chip, names)
	if err != nil {
		t.Skipf("%s does not configure the default set: %v", chip, err)
	}
	defer plan.Close()
	dir := t.TempDir()
	m := &captureMetrics{Names: names, dir: dir, plan: plan, Chip: chip, cupti: version}
	raw := rawStubImage(1, 2, 3, 4, 5, 6, 7)
	for _, tt := range []struct {
		name string
		data []byte
		err  string
	}{
		{"emulated profiler image", stubImage(1, 2, 3, 4, 5, 6, 7), "counter image is from chip STUB under CUPTI 27"},
		{"bare image", raw, "not a counter image file"},
		{"this chip under another CUPTI", counterImageFile(chip, version+1, raw), "under CUPTI"},
		{"another chip under this CUPTI", counterImageFile("STUB", version, raw), "counter image is from chip STUB"},
		{"cut short", counterImageFile(chip, version, raw)[:70], "its header says"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(dir, "image.cdi")
			if err := os.WriteFile(path, tt.data, 0o600); err != nil {
				t.Fatal(err)
			}
			if v, why := m.evaluate(path, 1); v != nil || !strings.Contains(why, tt.err) {
				t.Errorf("values %v, error %q; want none and an error containing %q", v, why, tt.err)
			}
		})
	}
	t.Logf("CUPTI %d refused five files for chip %s", version, chip)
}
