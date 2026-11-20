//go:build !tpu

package main

import (
	"math/rand/v2"
	"strings"
	"testing"
	"testing/synctest"

	"github.com/tmc/fuzztape"
)

// dstExec runs one input of m in a bubble of its own and returns its
// result. Machine.Exec makes no bubble, so dstExec makes one, as
// Machine.Run does, and fails t if the input leaves a goroutine behind.
func dstExec(t *testing.T, m fuzztape.Machine[*dstSystem], data []byte) fuzztape.Result {
	t.Helper()
	m.Bubble = false
	var res fuzztape.Result
	synctest.Test(t, func(*testing.T) { res = m.Exec(data) })
	return res
}

// dstInputs returns n inputs drawn from a fixed seed, so that a kill is
// found by the same input on every run.
func dstInputs(n int) [][]byte {
	rng := rand.New(rand.NewPCG(20261120, 1))
	inputs := make([][]byte, n)
	for i := range inputs {
		b := make([]byte, 256+rng.IntN(1792))
		for j := range b {
			b[j] = byte(rng.Uint32())
		}
		inputs[i] = b
	}
	return inputs
}

// A dstMutant is a planted bug, or a known one, the serving machine must
// catch.
type dstMutant struct {
	name string
	// label says what a kill shows: TESTED when the bug is in code the
	// machine runs unmodified, MODELED when the harness plants it, in its
	// mirror of cuda-only code or in its stand-in for code it does not
	// run, which the kill shows the machine would catch there.
	label string
	// knownBugs marks a bug in the code as it is, reached by the draws
	// dstMachine adds with knownBugs. Such a row fails once the bug is
	// fixed: then move the draw into the default machine and delete the
	// row.
	knownBugs bool
	// plant plants the bug and returns a function that removes it.
	plant func() func()
	// want is a substring of the failure that kills it.
	want string
}

func setFlag(p *bool) func() func() {
	return func() func() {
		*p = true
		return func() { *p = false }
	}
}

var dstMutants = []dstMutant{
	{
		name: "drain-spin", label: "TESTED", knownBugs: true,
		plant: func() func() { return func() {} },
		want:  "drain spun",
	},
	{
		// The transition accepting the setting is TESTED (see
		// TestServeDSTGenericTransition); that the generic backend then
		// ignores it is ARGUED from de0304c692 and modeled by the device.
		name: "generic-live-prefix-cache", label: "MODELED", knownBugs: true,
		plant: func() func() { return func() {} },
		want:  "prefix cache the generic backend does not have",
	},
	{
		name: "separate-prefill-collateral", label: "TESTED", knownBugs: true,
		plant: func() func() { return func() {} },
		want:  "ran in no failed step",
	},
	{
		name: "f32-bypass", label: "MODELED", plant: setFlag(&dstF32Bypass),
		want: "generic backend",
	},
	{
		name: "admit-past-limit", label: "MODELED", plant: setFlag(&dstAdmitPastLimit),
		want: "cut off",
	},
	{
		name: "prefixmutant_reuse", label: "TESTED", plant: setFlag(&servePrefixReuseMutant),
		want: "KV other than",
	},
	{
		name: "prefixmutant_counter", label: "TESTED", plant: setFlag(&servePrefixCounterMutant),
		want: "prefix_cache_hits_tokens",
	},
	{
		name: "revert-d9cd1207db", label: "MODELED", plant: setFlag(&dstNoFlushReset),
		want: "KV other than",
	},
	{
		name: "hash-only-match", label: "MODELED",
		plant: func() func() {
			dstHashOnly, kvHashMask = true, 0xff
			return func() { dstHashOnly, kvHashMask = false, ^uint64(0) }
		},
		want: "KV other than",
	},
	{
		// Validated by forcing the trigger: every preempt holds a
		// finished step result in flight (event preempt-inflight).
		name: "resume-counts-inflight-token", label: "MODELED", plant: setFlag(&dstResumeEarly),
		want: "the resume carried",
	},
	{
		name: "decode-position-skew", label: "MODELED", plant: setFlag(&dstPosSkew),
		want: "its record has",
	},
	{
		name: "restore-misaligned", label: "MODELED", plant: setFlag(&dstRestoreShift),
		want: "attends to KV other than",
	},
	{
		name: "reload-with-live-sequences", label: "MODELED", plant: setFlag(&dstReloadLive),
		want: "stale KV",
	},
	{
		name: "reload-keeps-prefix-pool", label: "MODELED", plant: setFlag(&dstReloadKeepPrefix),
		want: "stale KV",
	},
	{
		name: "reload-keeps-slot-prefixes", label: "MODELED", plant: setFlag(&dstReloadKeepSlots),
		want: "stale KV",
	},
	{
		name: "step-log-drops-records", label: "MODELED", plant: setFlag(&dstDropLog),
		want: "has no record",
	},
	{
		// Few inputs restore a block evicted in the same step (event
		// restore-evicted-same-step), so most kills come from blocks
		// stored before the rows that fill them ran.
		name: "store-flush-before-layer-loop", label: "MODELED", plant: setFlag(&dstStoreFirst),
		want: "KV other than",
	},
}

// TestServeDSTCalibration checks that the serving machine catches each
// bug in dstMutants, that the failing input replays to the same failure
// 100 times in 100, and that the honest controls pass the same inputs.
func TestServeDSTCalibration(t *testing.T) {
	if testing.Short() {
		t.Skip("calibration runs thousands of inputs")
	}
	inputs := dstInputs(3000)
	t.Run("controls", func(t *testing.T) {
		for _, c := range []struct {
			name  string
			plant func() func()
		}{
			{"honest", func() func() { return func() {} }},
			// With 8-bit block hashes, blocks collide; the honest match
			// compares tokens and must still pass.
			{"prefixhash_narrow", func() func() {
				kvHashMask = 0xff
				return func() { kvHashMask = ^uint64(0) }
			}},
		} {
			t.Run(c.name, func(t *testing.T) {
				defer c.plant()()
				m := dstMachine("", false)
				for i, in := range inputs[:1000] {
					if res := dstExec(t, m, in); res.Failure != nil {
						t.Fatalf("input %d: %s", i, res.Failure.Message)
					}
				}
			})
		}
	})
	for _, mu := range dstMutants {
		t.Run(mu.name, func(t *testing.T) {
			defer mu.plant()()
			m := dstMachine("", mu.knownBugs)
			// other counts the failures other than the one sought, by
			// their first words: under knownBugs, each is another known
			// bug, a new finding or a harness bug.
			other := make(map[string]int)
			defer func() {
				if len(other) > 0 {
					t.Logf("%s: other failures before the kill: %v", mu.name, other)
				}
			}()
			for i, in := range inputs {
				res := dstExec(t, m, in)
				if res.Failure == nil {
					continue
				}
				if !strings.Contains(res.Failure.Message, mu.want) {
					other[dstFailureClass(res.Failure.Message)]++
					continue
				}
				first := *res.Failure
				for range 100 {
					again := dstExec(t, m, in).Failure
					if again == nil || again.Phase != first.Phase || again.Op != first.Op || again.Message != first.Message {
						t.Fatalf("input %d replays to %+v, first %+v", i, again, first)
					}
				}
				t.Logf("%s (%s): killed by input %d (%d bytes, %d ops), failure in %s of op %d, replayed 100/100: %.200s",
					mu.name, mu.label, i, len(in), len(res.Records), first.Phase, first.Op, first.Message)
				return
			}
			if mu.knownBugs {
				t.Errorf("%s survived %d inputs: if the bug is fixed, move its draw into the default machine (dstMachine) and delete this row", mu.name, len(inputs))
				return
			}
			t.Errorf("%s survived %d inputs", mu.name, len(inputs))
		})
	}
}

// dstFailureClass names a failure by its message with request names,
// numbers and token lists removed.
func dstFailureClass(msg string) string {
	f := strings.FieldsFunc(msg, func(r rune) bool { return r == ' ' || r == ':' })
	var words []string
	for _, w := range f {
		if strings.ContainsAny(w, "0123456789[]") {
			continue
		}
		words = append(words, w)
		if len(words) == 6 {
			break
		}
	}
	return strings.Join(words, " ")
}

// TestServeDSTGenericTransition checks what the generic-live-prefix-cache
// row relies on: the settings transition the server installs for the
// generic backend must refuse a live serve.prefix_cache that
// checkGenericServing refuses when the backend is built with f32
// weights. It accepts it today, so the test skips until the refusal
// serve-trace owns lands; then the skip goes, with the row's knownBugs.
func TestServeDSTGenericTransition(t *testing.T) {
	prev := *defaultServeSettingsSnapshot()
	next := prev
	next.Prefill.PrefixCache = true
	next.Generation++
	if err := checkGenericServing(WeightF32, &next); err == nil {
		t.Fatalf("checkGenericServing accepts serve.prefix_cache with f32 weights; the generic backend has no prefix cache")
	}
	activated := false
	err := hostSettingsTransition(t.Context(), &prev, &next, func() { activated = true })
	if err == nil && activated {
		t.Skip("known bug: hostSettingsTransition accepts a live serve.prefix_cache the f32 generic backend does not serve; " +
			"skipped until serve-trace's refusal lands (DECISIONS.md 2026-11-20 serve-dst)")
	}
	if err == nil {
		t.Fatalf("hostSettingsTransition accepted serve.prefix_cache false->true without activating it")
	}
	if activated {
		t.Fatalf("hostSettingsTransition refused serve.prefix_cache (%v) but activated it", err)
	}
}
