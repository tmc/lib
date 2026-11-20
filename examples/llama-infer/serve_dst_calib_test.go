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
	// label says what a kill shows: TESTED when the bug is in the code
	// serveLoop runs, MODELED when it is in the harness's mirror of
	// cuda-only code, which the kill shows the machine would catch.
	label string
	// knownBugs builds the machine with the draws that reach known bugs.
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
		name: "generic-live-prefix-cache", label: "TESTED", knownBugs: true,
		plant: func() func() { return func() {} },
		want:  "prefix cache the generic backend does not have",
	},
	{
		name: "separate-prefill-collateral", label: "TESTED", knownBugs: true,
		plant: func() func() { return func() {} },
		want:  "ran in no failed step",
	},
	{
		name: "f32-bypass", label: "TESTED", plant: setFlag(&dstF32Bypass),
		want: "generic backend",
	},
	{
		name: "admit-past-limit", label: "TESTED", plant: setFlag(&dstAdmitPastLimit),
		want: "cut off",
	},
	{
		name: "prefixmutant_reuse", label: "TESTED", plant: setFlag(&servePrefixReuseMutant),
		want: "from KV other than",
	},
	{
		name: "prefixmutant_counter", label: "TESTED", plant: setFlag(&servePrefixCounterMutant),
		want: "prefix_cache_hits_tokens",
	},
	{
		name: "revert-d9cd1207db", label: "MODELED", plant: setFlag(&dstNoFlushReset),
		want: "from KV other than",
	},
	{
		name: "hash-only-match", label: "MODELED",
		plant: func() func() {
			dstHashOnly, kvHashMask = true, 0xff
			return func() { dstHashOnly, kvHashMask = false, ^uint64(0) }
		},
		want: "from KV other than",
	},
	{
		name: "step-log-drops-records", label: "MODELED", plant: setFlag(&dstDropLog),
		want: "has no record",
	},
	{
		name: "match-then-evict-no-pin", label: "MODELED", plant: setFlag(&dstStoreFirst),
		want: "from KV other than",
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
			for i, in := range inputs {
				res := dstExec(t, m, in)
				if res.Failure == nil {
					continue
				}
				if !strings.Contains(res.Failure.Message, mu.want) {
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
			t.Errorf("%s survived %d inputs", mu.name, len(inputs))
		})
	}
}
