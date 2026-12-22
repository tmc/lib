package layout

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// syncCorpus lists the directories of checked-in PTX that CheckSync is run
// on. Every .ptx file in them that mentions mbarrier must have an entry in
// TestCheckSyncCorpus.
var syncCorpus = []string{
	"../../isa/devicetable/ptxprobe",
	"../../isa/sass/testdata",
	"../../obs/cudaprof/advise/testdata/tensor",
	"../mega/testdata/golden",
}

// TestCheckSyncCorpus records the verdict on each kernel of our own PTX that
// uses mbarriers. A changed verdict is a finding either way.
func TestCheckSyncCorpus(t *testing.T) {
	probe := SyncLaunch{Block: [3]int{1, 1, 1}} // assembler probes, never launched
	umma := "_Z17umma_nvfp4_decodei14CUtensorMap_stS_S_S_PKfPf_param_"
	// Box bytes from the generator, tile/tcgen05/cudalower_umma.go:316-319
	// with NQ = 16 (TX = 20736 in the PTX): A 128*128, B NQ*128,
	// SFA 128*16, SFB NQ*16. param_0 is M; one decode row.
	ummaLaunch := SyncLaunch{
		Block: [3]int{128, 1, 1},
		Args:  map[string]int64{umma + "0": 1},
		TensorBytes: map[string]int64{
			umma + "1": 128 * 128, umma + "2": 16 * 128, umma + "3": 128 * 16, umma + "4": 16 * 16,
		},
	}
	// The dag_worker launch guard requires 128 threads and the grid the
	// file is named for; pointers are given as nonzero.
	mega := func(grid int) SyncLaunch {
		args := make(map[string]int64)
		for _, k := range []string{"dag_worker", "ordinary_task"} {
			for i := 0; i < 7; i++ {
				args[k+"_param_"+string(rune('0'+i))] = 1
			}
		}
		return SyncLaunch{Block: [3]int{128, 1, 1}, Grid: [3]int{grid, 1, 1}, Args: args}
	}
	// The umma kernels elect their MMA issuer with elect.sync.
	cta1 := SyncLaunch{Block: [3]int{128, 1, 1}, ElectLowest: true}
	cta2 := SyncLaunch{Block: [3]int{128, 1, 1}, Grid: [3]int{2, 1, 1}, ElectLowest: true}
	type want struct {
		verdict SyncVerdict
		line    int    // witness line, for rejections and unsupported kernels
		reason  string // witness message substring
	}
	unsupported := func(line int, reason string) want { return want{SyncUnsupported, line, reason} }
	tests := map[string]struct {
		launch  SyncLaunch
		kernels map[string]want
	}{
		"ptxprobe/clc.ptx":             {probe, map[string]want{"probe": unsupported(12, "not a resolved shared symbol")}},
		"ptxprobe/cpasyncmbarrier.ptx": {probe, map[string]want{"probe": unsupported(10, "notification form")}},
		"ptxprobe/fenceproxyasync.ptx": {probe, map[string]want{"probe": {SyncNoBarriers, 0, ""}}},
		"ptxprobe/mbarrier.ptx":        {SyncLaunch{}, map[string]want{"probe": unsupported(17, "not a resolved shared symbol")}},
		"ptxprobe/mbarriertx.ptx":      {SyncLaunch{}, map[string]want{"probe": unsupported(18, "not a resolved shared symbol")}},
		"ptxprobe/tma.ptx":             {probe, map[string]want{"probe": unsupported(16, "tensor map %rd1")}},
		"ptxprobe/tmagather4.ptx":      {probe, map[string]want{"probe": unsupported(15, "tensor map %rd1")}},
		"ptxprobe/tmaim2col.ptx":       {probe, map[string]want{"probe": unsupported(18, "tensor map %rd1")}},
		"ptxprobe/tmamulticast.ptx":    {probe, map[string]want{"probe": unsupported(24, "tensor map %rd1")}},
		// umma commits to mbar, which it never initializes (both cta_group::1 and cta_group::2).
		"testdata/tcgen05.cta1.sm_100a.ptx":      {cta1, map[string]want{"umma": {SyncRejected, 74, "used before mbarrier.init"}}},
		"testdata/tcgen05.cta2.mxf4.sm_100a.ptx": {cta2, map[string]want{"umma": {SyncRejected, 90, "used before mbarrier.init"}}},
		"testdata/tcgen05.cta2.mxf4.sm_103a.ptx": {cta2, map[string]want{"umma": {SyncRejected, 90, "used before mbarrier.init"}}},
		"testdata/tcgen05.cta2.sm_100a.ptx":      {cta2, map[string]want{"umma": {SyncRejected, 78, "used before mbarrier.init"}}},
		"tensor/umma_nvfp4.sm_103a.ptx":          {ummaLaunch, map[string]want{umma[:len(umma)-len("_param_")]: {SyncAccepted, 0, ""}}},
		"golden/cta-1cta.sm_80.ptx":              {mega(1), map[string]want{"dag_worker": unsupported(142, "depends on data"), "ordinary_task": {SyncNoBarriers, 0, ""}}},
		"golden/cta-1cta.sm_90.ptx":              {mega(1), map[string]want{"dag_worker": unsupported(142, "depends on data"), "ordinary_task": {SyncNoBarriers, 0, ""}}},
		"golden/cta-1cta.sm_121a.ptx":            {mega(1), map[string]want{"dag_worker": unsupported(114, "depends on data"), "ordinary_task": {SyncNoBarriers, 0, ""}}},
		"golden/device-2cta.sm_80.ptx":           {mega(2), map[string]want{"dag_worker": unsupported(140, "depends on data"), "ordinary_task": {SyncNoBarriers, 0, ""}}},
		"golden/device-2cta.sm_90.ptx":           {mega(2), map[string]want{"dag_worker": unsupported(140, "depends on data"), "ordinary_task": {SyncNoBarriers, 0, ""}}},
		"golden/device-2cta.sm_121a.ptx":         {mega(2), map[string]want{"dag_worker": unsupported(115, "depends on data"), "ordinary_task": {SyncNoBarriers, 0, ""}}},
	}

	var files []string
	for _, dir := range syncCorpus {
		m, err := filepath.Glob(filepath.Join(dir, "*.ptx"))
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range m {
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			if bytes.Contains(b, []byte("mbarrier")) {
				files = append(files, f)
			}
		}
	}
	var keys []string
	for k := range tests {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var found []string
	for _, f := range files {
		found = append(found, filepath.Join(filepath.Base(filepath.Dir(f)), filepath.Base(f)))
	}
	sort.Strings(found)
	if !slices.Equal(found, keys) {
		t.Fatalf("corpus files %v, table %v", found, keys)
	}

	counts := make(map[SyncVerdict]int)
	for _, f := range files {
		key := filepath.Join(filepath.Base(filepath.Dir(f)), filepath.Base(f))
		tt := tests[key]
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		m, err := ptx.ParseBytes(b)
		if err != nil {
			t.Fatalf("%s: %v", key, err)
		}
		checked := 0
		for _, k := range m.Kernels {
			if !k.Body {
				continue
			}
			w, ok := tt.kernels[k.Name]
			if !ok {
				t.Errorf("%s: kernel %s has no entry", key, k.Name)
				continue
			}
			checked++
			r, err := CheckSync(k, tt.launch)
			if err != nil {
				t.Errorf("%s %s: %v", key, k.Name, err)
				continue
			}
			counts[r.Verdict]++
			t.Logf("%s %s: %s %+v", key, k.Name, r.Verdict, r.Witness)
			if r.Verdict != w.verdict {
				t.Errorf("%s %s: %s %+v, want %s", key, k.Name, r.Verdict, r.Witness, w.verdict)
				continue
			}
			if w.verdict == SyncAccepted || w.verdict == SyncNoBarriers {
				continue
			}
			if r.Witness == nil || !strings.Contains(r.Witness.Message, w.reason) || !slices.Equal(r.Witness.Lines, []int{w.line}) {
				t.Errorf("%s %s: witness %+v, want line %d: %s", key, k.Name, r.Witness, w.line, w.reason)
			}
		}
		if checked != len(tt.kernels) {
			t.Errorf("%s: checked %d kernels, table has %d", key, checked, len(tt.kernels))
		}
	}
	t.Logf("%d files: %v", len(files), counts)
}

// The accepted corpus kernel must have phases to agree on.
func TestCheckSyncCorpusUMMAPhases(t *testing.T) {
	umma := "_Z17umma_nvfp4_decodei14CUtensorMap_stS_S_S_PKfPf_param_"
	k := syncKernel(t, "../../obs/cudaprof/advise/testdata/tensor/umma_nvfp4.sm_103a.ptx")
	r, err := CheckSync(k, SyncLaunch{
		Block: [3]int{128, 1, 1},
		Args:  map[string]int64{umma + "0": 1},
		TensorBytes: map[string]int64{
			umma + "1": 128 * 128, umma + "2": 16 * 128, umma + "3": 128 * 16, umma + "4": 16 * 16,
		},
	})
	if err != nil || r.Verdict != SyncAccepted {
		t.Fatalf("%v %s %+v", err, r.Verdict, r.Witness)
	}
	var ends, waits int
	for _, e := range r.Events {
		switch e.Kind {
		case SyncEventPhaseEnd:
			ends++
		case SyncEventWaitIssue:
			waits++
		}
	}
	if ends == 0 || waits == 0 {
		t.Fatalf("%d phase ends and %d waits", ends, waits)
	}
	t.Logf("%d events, %d roles, %d phase ends, %d waits, assumptions %q", len(r.Events), len(r.Roles), ends, waits, r.Assumptions)
}
