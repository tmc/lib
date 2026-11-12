package smtopology

import (
	"bufio"
	"encoding/json"
	"os"
	"regexp"
	"slices"
	"strconv"
	"testing"
)

// rawEnv names a sample file written by package icacheprobe's
// TestSharingMap: for each process and target SM, the target's time alone
// four times and beside each partner twice. The file is real data kept
// outside the tree; without it the test skips.
const rawEnv = "SMTOPOLOGY_ICACHE_RAW"

var rawProcess = regexp.MustCompile(`process=(\d+)`)

// TestSharingMapRaw reduces another probe's measured matrix with this
// package's set finding. The target alone before and after its partners
// stands for the two null arms.
func TestSharingMapRaw(t *testing.T) {
	path := os.Getenv(rawEnv)
	if path == "" {
		t.Skipf("set %s to a sample file of icacheprobe's TestSharingMap", rawEnv)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	type key struct{ process, target, sample int }
	alone := make(map[key]float64)
	var samples []Sample
	units := 0
	sc := bufio.NewScanner(f)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		var r struct {
			Sample, SMs   int
			NS            float64
			Note          string
			SMID, Partner *int
		}
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		m := rawProcess.FindStringSubmatch(r.Note)
		if m == nil || r.SMID == nil || r.Partner == nil {
			t.Fatalf("line lacks a process, target or partner: %s", sc.Bytes())
		}
		process, _ := strconv.Atoi(m[1])
		units = r.SMs
		if *r.Partner < 0 {
			alone[key{process, *r.SMID, r.Sample}] = r.NS
			continue
		}
		samples = append(samples, Sample{Level: "raw", Units: r.SMs, Process: 2*process + r.Sample, Victim: *r.SMID, Interferer: *r.Partner, Kind: ArmInterfered, NS: r.NS})
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	if len(samples) == 0 {
		t.Fatal("no samples")
	}
	for _, s := range slices.Clone(samples) {
		for i, kind := range []string{ArmNull, ArmNull2} {
			ns, ok := alone[key{s.Process / 2, s.Victim, 2*(s.Process%2) + i}]
			if !ok {
				t.Fatalf("target %d has no time alone in process %d", s.Victim, s.Process/2)
			}
			x := s
			x.Kind, x.NS = kind, ns
			samples = append(samples, x)
		}
	}
	m := Reduce(samples, "raw")
	l := Summarize(m)
	want := make([][]int, 4)
	for sm := range units {
		want[sm>>1&3] = append(want[sm>>1&3], sm)
	}
	if !slices.EqualFunc(l.Sets, want, slices.Equal[[]int]) {
		t.Errorf("sets %v, want %v", l.Sets, want)
	}
	t.Logf("%d of %d pairs, %d coupled, %d sets, %d not cliques, %d one-way, %d nested pairs, threshold %.4f (null spread %.4f), coupled ratio %+v, uncoupled %+v",
		l.Pairs, l.PairsTotal, l.Coupled, len(l.Sets), l.SetsNotClique, l.OneWay, len(l.Nested), l.Threshold, l.NullSpread, *l.CoupledRatio, *l.UncoupledRatio)
	if l.Pairs != l.PairsTotal || l.SetsNotClique != 0 || l.InSetsNot != 0 || l.OneWay != 0 {
		t.Errorf("%d of %d pairs, %d sets not cliques, %d uncoupled in sets, %d one-way", l.Pairs, l.PairsTotal, l.SetsNotClique, l.InSetsNot, l.OneWay)
	}
}
