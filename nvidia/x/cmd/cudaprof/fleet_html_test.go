package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func TestWriteFleetHTMLReplicaMode(t *testing.T) {
	samples := []advise.FleetSample{
		{
			Name:                    "tray-0.pprof",
			Ranks:                   4,
			Collectives:             8,
			Steps:                   4,
			WindowNanos:             4_000_000,
			MeanRankComputeNanos:    300_000,
			MaxRankComputeNanos:     350_000,
			MeanCollectiveWaitNanos: 40_000,
			MaxCollectiveWaitNanos:  50_000,
			ExposedCommPct:          18.5,
			HasStepSkew:             true,
			SkewP50Nanos:            12_000,
			SkewP95Nanos:            20_000,
			SkewP99Nanos:            24_000,
			TotalLaunchRatePerSec:   1200,
			EagerKernelRatio:        0.5,
			Straggler:               "TP2",
		},
		{
			Name:                    "tray-1.pprof",
			Ranks:                   4,
			Collectives:             8,
			Steps:                   4,
			WindowNanos:             4_050_000,
			MeanRankComputeNanos:    304_000,
			MaxRankComputeNanos:     355_000,
			MeanCollectiveWaitNanos: 42_000,
			MaxCollectiveWaitNanos:  52_000,
			ExposedCommPct:          19.1,
			HasStepSkew:             true,
			SkewP50Nanos:            13_000,
			SkewP95Nanos:            21_000,
			SkewP99Nanos:            25_000,
			TotalLaunchRatePerSec:   1210,
			EagerKernelRatio:        0.5,
			Straggler:               "TP2",
		},
		{
			Name:                    "tray-2.pprof",
			Ranks:                   4,
			Collectives:             8,
			Steps:                   4,
			WindowNanos:             3_980_000,
			MeanRankComputeNanos:    298_000,
			MaxRankComputeNanos:     348_000,
			MeanCollectiveWaitNanos: 39_000,
			MaxCollectiveWaitNanos:  49_000,
			ExposedCommPct:          18.2,
			HasStepSkew:             true,
			SkewP50Nanos:            11_500,
			SkewP95Nanos:            19_500,
			SkewP99Nanos:            23_000,
			TotalLaunchRatePerSec:   1195,
			EagerKernelRatio:        0.5,
			Straggler:               "TP2",
		},
	}

	rep := advise.AnalyzeReplicas(samples)
	var buf bytes.Buffer
	err := writeFleetHTML(&buf, fleetHTMLInput{
		Replica: &rep,
		Options: fleetOptions{
			align:       advise.AlignClock,
			window:      windowFlags{spec: "steady"},
			rankPattern: regexp.MustCompile(`TP\d+`),
		},
	})
	if err != nil {
		t.Fatalf("writeFleetHTML replica: %v", err)
	}
	html := buf.String()

	for _, want := range []string{
		"<!doctype html>",
		"Replica Noise Floor",
		"Replicas <strong>3</strong> tray(s)",
		"Window <code>steady</code>",
		`Rank filter <code>TP\d&#43;</code>`,
		`<svg class="strip-svg"`,
		`<rect class="band-a"`,
		`<circle class="dot-a"`,
		"Pinned straggler pattern: TP2 dominates 3/3 trays (100%)",
		">TP0</th>",
		">TP1</th>",
		">TP2</th>",
		">TP3</th>",
		"tray-0.pprof",
		"tray-1.pprof",
		"tray-2.pprof",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("replica HTML missing %q", want)
		}
	}
	if strings.Contains(html, "https://") || strings.Contains(html, "http://") {
		t.Errorf("replica HTML must be self-contained with no external URLs")
	}
}

func TestWriteFleetHTMLABModeAndEscaping(t *testing.T) {
	xssName := `tray-<script>alert("x")</script>&a.pprof`
	xssStraggler := `TP0"><img src=x onerror=alert(1)>`
	samplesA := []advise.FleetSample{
		{
			Name: xssName, Ranks: 4, Collectives: 8,
			WindowNanos: 4_000_000, MeanRankComputeNanos: 300_000, MaxRankComputeNanos: 350_000,
			MeanCollectiveWaitNanos: 50_000, MaxCollectiveWaitNanos: 60_000, ExposedCommPct: 20.0,
			TotalLaunchRatePerSec: 1000, EagerKernelRatio: 0.5, Straggler: xssStraggler,
		},
		{
			Name: "a1.pprof", Ranks: 4, Collectives: 8,
			WindowNanos: 4_010_000, MeanRankComputeNanos: 302_000, MaxRankComputeNanos: 352_000,
			MeanCollectiveWaitNanos: 51_000, MaxCollectiveWaitNanos: 61_000, ExposedCommPct: 20.2,
			TotalLaunchRatePerSec: 1005, EagerKernelRatio: 0.5, Straggler: xssStraggler,
		},
	}
	samplesB := []advise.FleetSample{
		{
			Name: "b0.pprof", Ranks: 4, Collectives: 8,
			WindowNanos: 4_005_000, MeanRankComputeNanos: 240_000, MaxRankComputeNanos: 250_000,
			MeanCollectiveWaitNanos: 10_000, MaxCollectiveWaitNanos: 12_000, ExposedCommPct: 8.0,
			TotalLaunchRatePerSec: 1002, EagerKernelRatio: 0.5, Straggler: "TP1",
		},
		{
			Name: "b1.pprof", Ranks: 4, Collectives: 8,
			WindowNanos: 4_008_000, MeanRankComputeNanos: 242_000, MaxRankComputeNanos: 252_000,
			MeanCollectiveWaitNanos: 11_000, MaxCollectiveWaitNanos: 13_000, ExposedCommPct: 8.2,
			TotalLaunchRatePerSec: 1004, EagerKernelRatio: 0.5, Straggler: "TP3",
		},
	}

	cmp := advise.CompareFleets(samplesA, samplesB)
	var buf bytes.Buffer
	err := writeFleetHTML(&buf, fleetHTMLInput{
		Compare: &cmp,
		Options: fleetOptions{
			align:  advise.AlignCollective,
			window: windowFlags{spec: `win<b>1</b>`},
		},
	})
	if err != nil {
		t.Fatalf("writeFleetHTML A/B: %v", err)
	}
	html := buf.String()

	for _, want := range []string{
		"A/B Comparison",
		"badge-signal",
		"badge-noise",
		"badge-insuff",
		"SIGNAL:",
		"NOISE:",
		"INSUFFICIENT_REPLICAS:",
		`<rect class="band-a"`,
		`<rect class="band-b"`,
		`<circle class="dot-a"`,
		`<circle class="dot-b"`,
		`<line class="delta-line"`,
		"tray-&lt;script&gt;alert(&#34;x&#34;)&lt;/script&gt;&amp;a.pprof",
		"win&lt;b&gt;1&lt;/b&gt;",
	} {
		if !strings.Contains(html, want) {
			t.Errorf("A/B HTML missing %q", want)
		}
	}
	for _, forbidden := range []string{
		`<script>alert("x")</script>`,
		`<img src=x onerror=alert(1)>`,
		`win<b>1</b>`,
	} {
		if strings.Contains(html, forbidden) {
			t.Errorf("A/B HTML leaked unescaped string %q", forbidden)
		}
	}
}

func TestFleetCommandHTMLFlagReplicaAndAB(t *testing.T) {
	dir := t.TempDir()
	jitters := []int64{-2000, 0, 2000}
	var pathsA, pathsB []string
	for i, j := range jitters {
		pathsA = append(pathsA, writeFleetTestCapture(t, dir, fmt.Sprintf("a%d.pprof", i),
			1_000_000, uint64(300_000+j), 50_000, 2))
		pathsB = append(pathsB, writeFleetTestCapture(t, dir, fmt.Sprintf("b%d.pprof", i),
			1_000_000, uint64(240_000+j), 10_000, uint64(i%4)))
	}

	// 1. Replica-only CLI -html.
	repHTMLPath := filepath.Join(dir, "replica.html")
	var out, errBuf bytes.Buffer
	repArgs := append([]string{"-rank-pattern", `TP\d+`, "-html", repHTMLPath}, pathsA...)
	if err := runFleetCommand(repArgs, &out, &errBuf); err != nil {
		t.Fatalf("replica -html: %v", err)
	}
	repBytes, err := os.ReadFile(repHTMLPath)
	if err != nil {
		t.Fatalf("read replica HTML: %v", err)
	}
	repHTML := string(repBytes)
	if !strings.Contains(repHTML, "Replica Noise Floor") || !strings.Contains(repHTML, `<svg class="strip-svg"`) {
		t.Errorf("replica HTML missing expected dashboard sections")
	}
	if !strings.Contains(out.String(), "Fleet replica noise floor (3 capture(s))") {
		t.Errorf("stdout table should still be emitted when -html is set")
	}

	// 2. A/B CLI -html.
	abHTMLPath := filepath.Join(dir, "ab.html")
	out.Reset()
	errBuf.Reset()
	abArgs := []string{
		"-rank-pattern", `TP\d+`,
		"-html", abHTMLPath,
		"-a", strings.Join(pathsA, ","),
		"-b", strings.Join(pathsB, ","),
	}
	if err := runFleetCommand(abArgs, &out, &errBuf); err != nil {
		t.Fatalf("A/B -html: %v", err)
	}
	abBytes, err := os.ReadFile(abHTMLPath)
	if err != nil {
		t.Fatalf("read A/B HTML: %v", err)
	}
	abHTML := string(abBytes)
	for _, want := range []string{
		"A/B Comparison",
		"badge-signal",
		`<svg class="strip-svg"`,
		`<circle class="dot-a"`,
		`<circle class="dot-b"`,
		"Straggler-Rank Heatmap",
		"Per-Tray Summary",
	} {
		if !strings.Contains(abHTML, want) {
			t.Errorf("A/B CLI HTML missing %q", want)
		}
	}
}
