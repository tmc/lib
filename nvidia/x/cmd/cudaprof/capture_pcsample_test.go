package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudasass"
)

// TestPCSampleRecordsDecode pins the PC sample record kind through the
// journal reader. Like every other kind it is closed: a reader that met it
// and did not know it would refuse the whole capture, which is why the agent
// writes it only when this process asked for it.
func TestPCSampleRecordsDecode(t *testing.T) {
	dir := t.TempDir()
	journalPath := filepath.Join(dir, "capture.journal")
	appendRecords(t, journalPath, moduleSessionID(t), 1234, 1, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability"}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"k","valid":true,"start":100,"end":200,"module_id":22}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsample","module_id":22,"pc_offset":112,"pc_samples":9,"pc_function":"fused_gate","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_long_scoreboard":6,"smsp__pcsamp_warps_issue_stalled_selected":3}}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsample","module_id":23,"pc_offset":16,"pc_samples":4,"pc_function":"fused_gate","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_wait":4}}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsampling","pc_period":10,"pc_hardware_bytes":16777216,"pc_distinct":13,"pc_written":13,"pc_folded":78,"pc_total":144,"pc_hw_dropped":0,"pc_unkeyed":0,"pc_overflows":0}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1}`)},
	})

	_, _, metrics, activities, _, _, err := observeJournal(journalPath, moduleSession, 1234, 0)
	if err != nil {
		t.Fatalf("a PC sample record cost the whole capture: %v", err)
	}
	if len(activities) != 1 {
		t.Fatalf("got %d activities, want 1: PC samples must not enter the activity totals", len(activities))
	}
	if len(metrics.pcSamples) != 2 {
		t.Fatalf("got %d PC samples, want 2", len(metrics.pcSamples))
	}
	if got := metrics.pcSamples[0]; got.ModuleID != 22 || got.Offset != 112 || got.Samples != 9 || got.Function != "fused_gate" || got.Reasons["smsp__pcsamp_warps_issue_stalled_long_scoreboard"] != 6 || got.Reasons["smsp__pcsamp_warps_issue_stalled_selected"] != 3 {
		t.Errorf("PC sample = %+v", got)
	}
	// The summary is what says how much of the run the samples above account
	// for. Folded below Total is the honest state, not a failure, so the
	// numbers have to survive rather than be collapsed into the samples.
	if metrics.pcSampling == nil {
		t.Fatal("no sampling summary")
	}
	if got := *metrics.pcSampling; got.Period != 10 || got.Distinct != 13 || got.Folded != 78 || got.Total != 144 || got.Dropped != 66 {
		t.Errorf("sampling summary = %+v", got)
	}
}

// TestPCSampleRecordRejectsUnknownKind keeps the kind closed from the inside
// too: the record kind carries several payload kinds, and one this reader
// does not know must fail rather than be counted as a sample of nothing.
func TestPCSampleRecordRejectsUnknownKind(t *testing.T) {
	dir := t.TempDir()
	journalPath := filepath.Join(dir, "capture.journal")
	appendRecords(t, journalPath, moduleSessionID(t), 1234, 1, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability"}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcwhatever"}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected"}`)},
	})
	if _, _, _, _, _, _, err := observeJournal(journalPath, moduleSession, 1234, 0); err == nil {
		t.Fatal("an unknown PC sample payload was accepted")
	}
}

func TestPCSampleRecordRejectsMissingReasons(t *testing.T) {
	cases := []struct {
		name    string
		payload string
	}{
		{
			name:    "missing reasons",
			payload: `{"kind":"pcsample","module_id":22,"pc_offset":112,"pc_samples":9,"pc_function":"fused_gate"}`,
		},
		{
			name:    "empty reasons",
			payload: `{"kind":"pcsample","module_id":22,"pc_offset":112,"pc_samples":9,"pc_function":"fused_gate","pc_reasons":{}}`,
		},
		{
			name:    "mismatched reason sum",
			payload: `{"kind":"pcsample","module_id":22,"pc_offset":112,"pc_samples":9,"pc_function":"fused_gate","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_wait":5}}`,
		},
		{
			name:    "zero reason count",
			payload: `{"kind":"pcsample","module_id":22,"pc_offset":112,"pc_samples":9,"pc_function":"fused_gate","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_wait":9,"smsp__pcsamp_warps_issue_stalled_selected":0}}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			journalPath := filepath.Join(dir, "capture.journal")
			appendRecords(t, journalPath, moduleSessionID(t), 1234, 1, []wire.Record{
				{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
				{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability"}`)},
				{Kind: wire.KindPCSample, Payload: []byte(tc.payload)},
				{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected"}`)},
			})
			if _, _, _, _, _, _, err := observeJournal(journalPath, moduleSession, 1234, 0); err == nil {
				t.Fatalf("accepted PC sample without valid stall reasons: %s", tc.payload)
			}
		})
	}
}

// fusedGateSASS is a disassembly with the shape nvdisasm produces: a function,
// addresses, and the line comments that carry the program site.
const fusedGateSASS = `	.target	sm_121

//--------------------- .text.fused_gate          --------------------------
	.section	.text.fused_gate,"ax",@progbits
        .global         fused_gate
        .type           fused_gate,@function
fused_gate:
.text.fused_gate:
	//## File "fused_gate.cu", line 3
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
	//## File "kernels.go", line 15
        /*0010*/                   S2R R11, SR_CTAID.X ;
        /*0020*/                   LDCU UR4, c[0x0][0x360] ;
	//## File "kernels.go", line 17
        /*0030*/                   FFMA R5, R4, R6, R7 ;
`

// TestPCSampleResolvesOffset is the join the whole projection rests on: CUPTI
// reports a function and a byte offset into it, and a per-line total needs the
// instruction's position and the line it came from.
func TestPCSampleResolvesOffset(t *testing.T) {
	dis, err := cudasass.ParseString(fusedGateSASS)
	if err != nil {
		t.Fatal(err)
	}
	code := &moduleCode{name: "module-0000-id22", dis: dis}
	tests := []struct {
		name    string
		fn      string
		offset  uint64
		ordinal int
		file    string
		line    int
	}{
		{"first", "fused_gate", 0x0, 1, "fused_gate.cu", 3},
		{"program line", "fused_gate", 0x10, 2, "kernels.go", 15},
		{"carried line", "fused_gate", 0x20, 3, "kernels.go", 15},
		{"last", "fused_gate", 0x30, 4, "kernels.go", 17},
		// An offset between instructions belongs to no instruction. It is
		// reported as unresolved rather than rounded down: a per-line total
		// that guesses is worse than one that says it does not know.
		{"unaligned", "fused_gate", 0x18, 0, "", 0},
		{"unknown function", "other", 0x0, 0, "", 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			name, ordinal, file, line := code.resolve(tt.fn, tt.offset)
			if ordinal != tt.ordinal || file != tt.file || line != tt.line {
				t.Errorf("resolve(%q, %#x) = %q %d %q:%d, want ordinal %d at %q:%d", tt.fn, tt.offset, name, ordinal, file, line, tt.ordinal, tt.file, tt.line)
			}
		})
	}
}

// TestPCSamplesProjectFrames builds the profile the sampler contributes and
// checks it has the shape the line tables read: a leaf SASS frame carrying
// the instruction's ordinal, the kernel's own frame carrying the program
// line, and the module label that says which build ran.
func TestPCSamplesProjectFrames(t *testing.T) {
	dis, err := cudasass.ParseString(fusedGateSASS)
	if err != nil {
		t.Fatal(err)
	}
	c := &cudacapture.Capture{Profile: &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		Sample:     []*profile.Sample{{Value: []int64{100}}},
	}}
	b := &pcBuilder{p: c.Profile, width: 2, functions: map[string]*profile.Function{}, locations: map[string]*profile.Location{}}
	c.Profile.SampleType = append(c.Profile.SampleType, &profile.ValueType{Type: pcSampleType, Unit: "samples"})
	c.Profile.Sample[0].Value = append(c.Profile.Sample[0].Value, 0)
	b.add(deviceCount{ModuleID: 22, Function: "fused_gate", Offset: 0x10, Value: 7}, &moduleCode{name: "module-0000-id22", dis: dis})

	if len(c.Profile.Sample) != 2 {
		t.Fatalf("got %d samples, want 2", len(c.Profile.Sample))
	}
	s := c.Profile.Sample[1]
	if s.Value[1] != 7 {
		t.Errorf("sample value = %v, want 7 in the PC dimension", s.Value)
	}
	if ids := s.Label["module_id"]; len(ids) != 1 || ids[0] != "22" {
		t.Errorf("module label = %v, want 22", s.Label["module_id"])
	}
	f := deviceFrames(s)
	if f.kernel != "fused_gate" {
		t.Errorf("kernel = %q, want fused_gate", f.kernel)
	}
	if f.sassLine != 2 {
		t.Errorf("SASS ordinal = %d, want 2", f.sassLine)
	}
	if f.site.File != "kernels.go" || f.site.Line != 15 {
		t.Errorf("site = %+v, want kernels.go:15", f.site)
	}
	// A profile pprof cannot parse is not a profile. The projection writes
	// its own function and location IDs beside the ones the activity builder
	// wrote, and a collision there is invisible until a reader rejects it.
	if err := c.Profile.CheckValid(); err != nil {
		t.Errorf("projected profile is invalid: %v", err)
	}
}

// TestPCSamplesReachTheCapture runs the whole path: a result carrying PC
// samples must publish a capture whose profile totals them, with the samples
// that are not PC samples widened rather than silently truncated.
func TestPCSamplesReachTheCapture(t *testing.T) {
	scratch := t.TempDir()
	out := filepath.Join(t.TempDir(), "capture.pprof")
	result := captureResult{
		Session:    moduleSession,
		TargetPID:  1234,
		Outcome:    captureOutcomeCollected,
		ScratchDir: scratch,
		Activities: []captureActivity{{Subtype: "kernel", Name: "fused_gate", Valid: true, Start: 100, End: 200}},
		PCSamples: []capturePCSample{{
			ModuleID: 22,
			Function: "fused_gate",
			Offset:   0x10,
			Samples:  7,
			Reasons: map[string]uint64{
				"smsp__pcsamp_warps_issue_stalled_long_scoreboard": 5,
				"smsp__pcsamp_warps_issue_stalled_selected":        2,
			},
		}},
		PCSampling: &capturePCSampling{Period: 10, Distinct: 1, Written: 1, Folded: 7, Total: 7},
	}
	if err := writeCaptureStatus(out, result, captureArtifactBudget{}); err != nil {
		t.Fatalf("write capture: %v", err)
	}
	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	c, err := cudacapture.Read(f)
	if err != nil {
		t.Fatalf("read capture: %v", err)
	}
	totals := make(map[string]int64)
	for i, st := range c.Profile.SampleType {
		for _, s := range c.Profile.Sample {
			if i >= len(s.Value) {
				t.Fatalf("sample %v was not widened to the new dimension", s.Value)
			}
			totals[st.Type] += s.Value[i]
		}
	}
	if totals[pcSampleType] != 7 {
		t.Errorf("PC samples total %d, want 7", totals[pcSampleType])
	}
	if totals["stall_mem"] != 5 {
		t.Errorf("stall_mem total %d, want 5", totals["stall_mem"])
	}
	if totals["inst_executed"] != 2 {
		t.Errorf("inst_executed total %d, want 2", totals["inst_executed"])
	}
}

func TestPCSamplingZeroStallReasonsFailsCapture(t *testing.T) {
	dir := t.TempDir()
	writeHandshake(t, dir, moduleSession, 1234, 1)
	appendRecords(t, filepath.Join(dir, "capture.journal"), moduleSessionID(t), 1234, 1, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","pc_sampling":"requested","pc_sampling_period":10}`)},
		{Kind: wire.KindFailure, Payload: []byte(`{"state":"cupti_unavailable","operation":"cuptiPCSamplingGetNumStallReasons","result":0,"message":"CUPTI_SUCCESS"}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"fused_gate","valid":true,"start":100,"end":200}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1}`)},
	})
	got := observeCaptureSession(captureResult{TargetPID: 1234}, dir, moduleSession, observeOptions{injectionRequested: true})
	if got.CaptureSuccess {
		t.Fatalf("CaptureSuccess = true on zero stall-reason failure: %+v", got)
	}
	if got.Outcome != captureOutcomeUnsupported {
		t.Fatalf("Outcome = %q, want %q", got.Outcome, captureOutcomeUnsupported)
	}
	if got.CaptureError != "cupti_unavailable: cuptiPCSamplingGetNumStallReasons: CUPTI_SUCCESS" {
		t.Fatalf("CaptureError = %q", got.CaptureError)
	}
}

func TestPCSamplingWorkerSummaryMerged(t *testing.T) {
	dir := completenessSession(t, completenessWorker{
		process:    50,
		generation: 60,
		records: []wire.Record{
			{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
			{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","pc_sampling":"requested"}`)},
			{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"worker_kernel","valid":true,"start":10,"end":20}`)},
			{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsample","module_id":3,"pc_offset":64,"pc_samples":19,"pc_function":"worker_kernel","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_long_scoreboard":19}}`)},
			{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsampling","pc_period":10,"pc_hardware_bytes":16777216,"pc_distinct":1,"pc_written":1,"pc_folded":19,"pc_total":19}`)},
			{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1}`)},
		},
	})
	got := observeCompleteness(t, dir)
	if !got.CaptureSuccess || got.Outcome != captureOutcomeCollected {
		t.Fatalf("outcome = %q, success = %v", got.Outcome, got.CaptureSuccess)
	}
	if len(got.PCSamples) != 1 || got.PCSamples[0].Function != "worker_kernel" || got.PCSamples[0].Samples != 19 {
		t.Fatalf("PCSamples = %+v", got.PCSamples)
	}
	if got.PCSampling == nil || got.PCSampling.Folded != 19 || got.PCSampling.Total != 19 {
		t.Fatalf("PCSampling = %+v", got.PCSampling)
	}
}

func TestPCSamplingLossMarksCapturePartial(t *testing.T) {
	cases := []struct {
		name        string
		summaryJSON string
		wantDropped uint64
	}{
		{
			name:        "table overflow drops samples",
			summaryJSON: `{"kind":"pcsampling","pc_period":10,"pc_hardware_bytes":16777216,"pc_distinct":1024,"pc_written":1024,"pc_folded":15244,"pc_total":2061813,"pc_hw_dropped":0,"pc_unkeyed":0,"pc_overflows":0}`,
			wantDropped: 2061813 - 15244,
		},
		{
			name:        "buffer overflows",
			summaryJSON: `{"kind":"pcsampling","pc_period":10,"pc_hardware_bytes":16777216,"pc_distinct":1,"pc_written":1,"pc_folded":7,"pc_total":7,"pc_hw_dropped":0,"pc_unkeyed":0,"pc_overflows":3}`,
			wantDropped: 0,
		},
		{
			name:        "hardware dropped samples",
			summaryJSON: `{"kind":"pcsampling","pc_period":10,"pc_hardware_bytes":16777216,"pc_distinct":1,"pc_written":1,"pc_folded":7,"pc_total":12,"pc_hw_dropped":5,"pc_unkeyed":0,"pc_overflows":0}`,
			wantDropped: 5,
		},
		{
			name:        "unkeyed symbol",
			summaryJSON: `{"kind":"pcsampling","pc_period":10,"pc_hardware_bytes":16777216,"pc_distinct":1,"pc_written":1,"pc_folded":7,"pc_total":11,"pc_hw_dropped":0,"pc_unkeyed":4,"pc_overflows":0}`,
			wantDropped: 4,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			writeHandshake(t, dir, moduleSession, 1234, 1)
			appendRecords(t, filepath.Join(dir, "capture.journal"), moduleSessionID(t), 1234, 1, []wire.Record{
				{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
				{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","pc_sampling":"requested","pc_sampling_period":10}`)},
				{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"fused_gate","valid":true,"start":100,"end":200}`)},
				{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsample","module_id":22,"pc_offset":16,"pc_samples":7,"pc_function":"fused_gate","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_wait":7}}`)},
				{Kind: wire.KindPCSample, Payload: []byte(tc.summaryJSON)},
				{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1}`)},
			})
			got := observeCaptureSession(captureResult{TargetPID: 1234}, dir, moduleSession, observeOptions{injectionRequested: true})
			if got.RunCompleteness != runPartial {
				t.Fatalf("RunCompleteness = %q, want %q", got.RunCompleteness, runPartial)
			}
			if got.CaptureSuccess {
				t.Fatalf("CaptureSuccess = true, want false on PC sampling loss: %+v", got)
			}
			if got.Outcome == captureOutcomeCollected {
				t.Fatalf("Outcome = %q, must not be %q on PC sampling loss", got.Outcome, captureOutcomeCollected)
			}
			if got.PCSampling == nil {
				t.Fatal("missing PCSampling summary")
			}
			if got.PCSampling.Dropped != tc.wantDropped {
				t.Fatalf("PCSampling.Dropped = %d, want %d", got.PCSampling.Dropped, tc.wantDropped)
			}
		})
	}
}

// TestPCSamplingNonUser separates a capture CUPTI sampled and attributed
// nothing in from an idle one: both have no PC record, and only the first
// has non-user samples.
func TestPCSamplingNonUser(t *testing.T) {
	const totals = `{"kind":"pcsampling","pc_period":10,"pc_hardware_bytes":16777216,"pc_distinct":%d,"pc_written":%d,"pc_folded":%d,"pc_total":%d,"pc_non_user":%d,"pc_dropped":0,"pc_hw_dropped":0,"pc_unkeyed":0,"pc_overflows":0}`
	for _, tt := range []struct {
		name     string
		distinct int
		nonUser  uint64
		lost     bool
	}{
		{"idle", 0, 0, false},
		{"every sample non-user", 0, 25728, true},
		{"some samples non-user", 1, 25728, false},
		{"no sample non-user", 1, 0, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			writeHandshake(t, dir, moduleSession, 1234, 1)
			records := []wire.Record{
				{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
				{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","pc_sampling":"requested","pc_sampling_period":10}`)},
				{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"fused_gate","valid":true,"start":100,"end":200}`)},
			}
			if tt.distinct > 0 {
				records = append(records, wire.Record{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsample","module_id":22,"pc_offset":16,"pc_samples":7,"pc_function":"fused_gate","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_wait":7}}`)})
			}
			records = append(records,
				wire.Record{Kind: wire.KindPCSample, Payload: []byte(fmt.Sprintf(totals, tt.distinct, tt.distinct, 7*tt.distinct, 7*tt.distinct, tt.nonUser))},
				wire.Record{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1}`)})
			appendRecords(t, filepath.Join(dir, "capture.journal"), moduleSessionID(t), 1234, 1, records)
			got := observeCaptureSession(captureResult{TargetPID: 1234}, dir, moduleSession, observeOptions{injectionRequested: true})
			if got.PCSampling == nil || got.PCSampling.NonUser != tt.nonUser {
				t.Fatalf("PCSampling = %+v, want non_user %d", got.PCSampling, tt.nonUser)
			}
			if lost := got.Outcome == captureOutcomePartialPCSampling && !got.CaptureSuccess && got.RunCompleteness == runPartial; lost != tt.lost {
				t.Errorf("outcome %q success %v completeness %q (%s), want PC sampling failed = %v", got.Outcome, got.CaptureSuccess, got.RunCompleteness, got.CaptureError, tt.lost)
			}
			if tt.lost && !strings.Contains(got.CaptureError, "pc sampling attributed nothing: CUPTI took 25728 sample(s)") {
				t.Errorf("capture error %q does not say the samples were taken and attributed to nothing", got.CaptureError)
			}
		})
	}
}

func TestPCSamplingFoldsAcrossTableFlushes(t *testing.T) {
	dir := t.TempDir()
	writeHandshake(t, dir, moduleSession, 1234, 1)
	appendRecords(t, filepath.Join(dir, "capture.journal"), moduleSessionID(t), 1234, 1, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","pc_sampling":"requested","pc_sampling_period":10}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"fused_gate","valid":true,"start":100,"end":200}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsample","module_id":22,"pc_offset":16,"pc_samples":9,"pc_function":"fused_gate","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_long_scoreboard":6,"smsp__pcsamp_warps_issue_stalled_selected":3}}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsample","module_id":22,"pc_offset":32,"pc_samples":4,"pc_function":"fused_gate","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_wait":4}}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsample","module_id":22,"pc_offset":16,"pc_samples":5,"pc_function":"fused_gate","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_long_scoreboard":2,"smsp__pcsamp_warps_issue_stalled_wait":3}}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsampling","pc_period":10,"pc_hardware_bytes":16777216,"pc_distinct":3,"pc_written":3,"pc_folded":18,"pc_total":18,"pc_dropped":0,"pc_hw_dropped":0,"pc_unkeyed":0,"pc_overflows":0}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":1}`)},
	})
	got := observeCaptureSession(captureResult{TargetPID: 1234}, dir, moduleSession, observeOptions{injectionRequested: true})
	if !got.CaptureSuccess || got.RunCompleteness != runComplete || got.Outcome != captureOutcomeCollected {
		t.Fatalf("got outcome=%q completeness=%q success=%v err=%q", got.Outcome, got.RunCompleteness, got.CaptureSuccess, got.CaptureError)
	}
	if len(got.PCSamples) != 2 {
		t.Fatalf("len(PCSamples) = %d, want 2 folded PCs", len(got.PCSamples))
	}
	first := got.PCSamples[0]
	if first.ModuleID != 22 || first.Function != "fused_gate" || first.Offset != 16 || first.Samples != 14 {
		t.Fatalf("first folded PC = %+v", first)
	}
	if first.Reasons["smsp__pcsamp_warps_issue_stalled_long_scoreboard"] != 8 || first.Reasons["smsp__pcsamp_warps_issue_stalled_selected"] != 3 || first.Reasons["smsp__pcsamp_warps_issue_stalled_wait"] != 3 {
		t.Fatalf("first folded PC reasons = %+v", first.Reasons)
	}
	if got.PCSampling == nil || got.PCSampling.Distinct != 2 || got.PCSampling.Written != 2 || got.PCSampling.Folded != 18 || got.PCSampling.Total != 18 || got.PCSampling.Dropped != 0 {
		t.Fatalf("PCSampling = %+v", got.PCSampling)
	}
}

func TestPCSamplingUncoveredHotKernelMarksCapturePartial(t *testing.T) {
	dir := t.TempDir()
	writeHandshake(t, dir, moduleSession, 1234, 1)
	appendRecords(t, filepath.Join(dir, "capture.journal"), moduleSessionID(t), 1234, 1, []wire.Record{
		{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
		{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability","pc_sampling":"requested","pc_sampling_period":10}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"covered_kernel","valid":true,"start":100,"end":9100}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"uncovered_hot_kernel","valid":true,"start":9100,"end":10000}`)},
		{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"tiny_cold_kernel","valid":true,"start":10000,"end":10050}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsample","module_id":22,"pc_offset":16,"pc_samples":20,"pc_function":"covered_kernel","pc_reasons":{"smsp__pcsamp_warps_issue_stalled_wait":20}}`)},
		{Kind: wire.KindPCSample, Payload: []byte(`{"kind":"pcsampling","pc_period":10,"pc_hardware_bytes":16777216,"pc_distinct":1,"pc_written":1,"pc_folded":20,"pc_total":20,"pc_dropped":0,"pc_hw_dropped":0,"pc_unkeyed":0,"pc_overflows":0}`)},
		{Kind: wire.KindFinalized, Payload: []byte(`{"state":"collected","activity":3}`)},
	})
	got := observeCaptureSession(captureResult{TargetPID: 1234}, dir, moduleSession, observeOptions{injectionRequested: true})
	if got.RunCompleteness != runPartial {
		t.Fatalf("RunCompleteness = %q, want %q", got.RunCompleteness, runPartial)
	}
	if got.CaptureSuccess {
		t.Fatalf("CaptureSuccess = true, want false on uncovered >=1%% kernel: %+v", got)
	}
	if got.Outcome != captureOutcomePartialPCSampling {
		t.Fatalf("Outcome = %q, want %q", got.Outcome, captureOutcomePartialPCSampling)
	}
	if got.PCSampling == nil || len(got.PCSampling.UncoveredHotKernels) != 1 || got.PCSampling.UncoveredHotKernels[0] != "uncovered_hot_kernel" {
		t.Fatalf("UncoveredHotKernels = %v, want [uncovered_hot_kernel]", got.PCSampling)
	}
}
