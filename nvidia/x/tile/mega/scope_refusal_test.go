package mega_test

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/taskgraph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestCTAProducerWiderConsumerRefused(t *testing.T) {
	golden, err := os.ReadFile("testdata/golden/cta-device-refusal.txt")
	if err != nil {
		t.Fatal(err)
	}
	for _, target := range []mega.Target{mega.SM80, mega.SM90, mega.SM121a} {
		for _, consumer := range []taskgraph.Scope{taskgraph.ScopeDevice, taskgraph.ScopeSystem} {
			for _, policy := range []mega.Policy{mega.WavePolicy, mega.CountedPolicy} {
				t.Run(fmt.Sprintf("%s/%s/%v", target, scopeLabel(consumer), policy), func(t *testing.T) {
					g, ops := scopePair(t, taskgraph.ScopeCTA, consumer)
					grid := mega.Grid{CTAs: 1, ThreadsPerCTA: 128, Policy: policy, MaxElements: 1}
					want := fmt.Sprintf("task %q at CTA scope has non-CTA consumer %q; an mbarrier cannot publish at %s scope", "produce", "consume", scopeLabel(consumer))
					if consumer == taskgraph.ScopeDevice && want != strings.TrimSpace(string(golden)) {
						t.Fatalf("device refusal expectation differs from golden: %q", want)
					}
					p, err := mega.NewProgram(g, ops, grid, target)
					if p != nil || err == nil || err.Error() != want {
						t.Fatalf("CTA publication admitted: program=%v err=%v; want %s", p, err, want)
					}
					code, err := mega.ProgramSource(g, ops, grid, target)
					if code != "" || err == nil || err.Error() != want {
						t.Fatalf("CTA publication source admitted: err=%v; want %s", err, want)
					}
				})
			}
		}
	}
}
