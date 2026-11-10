package faultbench

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const testSeed = 4_242_424_242_424

func plantDefault(t *testing.T, seed uint64) *Key {
	t.Helper()
	k, err := Plant(seed, DefaultSpec(), DefaultCauseMap())
	if err != nil {
		t.Fatal(err)
	}
	return k
}

func TestPlantDeterministic(t *testing.T) {
	a, b := plantDefault(t, testSeed), plantDefault(t, testSeed)
	if !reflect.DeepEqual(a, b) {
		t.Fatal("same seed planted different keys")
	}
	c := plantDefault(t, testSeed+1)
	if reflect.DeepEqual(a.Instances, c.Instances) && reflect.DeepEqual(a.Blinded, c.Blinded) {
		t.Error("seeds differing by one planted the same benchmark")
	}
	// The key must be rebuildable from its seed on any Go release, so its
	// draws are pinned. The cause map digest is left out: editing the map
	// changes no draw.
	data, err := json.Marshal([]any{a.Instances, a.Blinded, a.HeldOut})
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	if got, want := hex.EncodeToString(sum[:8]), "b07a68af4a004850"; got != want {
		t.Errorf("key digest %s, want %s: the draws changed for a fixed seed", got, want)
	}
}

func TestPlantShape(t *testing.T) {
	k := plantDefault(t, testSeed)
	spec := DefaultSpec()
	sizes := make(map[Class]map[int64]bool)
	faults := 0
	for _, f := range k.Instances {
		if f.Class == NoFault {
			continue
		}
		faults++
		if sizes[f.Class] == nil {
			sizes[f.Class] = make(map[int64]bool)
		}
		if sizes[f.Class][f.Size] {
			t.Errorf("class %s planted size %d twice", f.Class, f.Size)
		}
		sizes[f.Class][f.Size] = true
	}
	if faults < 10 || len(sizes) != 5 {
		t.Fatalf("planted %d faults over %d classes, want at least 10 over 5", faults, len(sizes))
	}
	for c, s := range sizes {
		if len(s) < 2 {
			t.Errorf("class %s has %d sizes, want at least 2", c, len(s))
		}
	}
	runs := make([]int, len(k.Instances))
	noFault := 0
	for n, r := range k.Blinded {
		if r.ID != fmt.Sprintf("b%03d", n+1) || r.Arm != "" {
			t.Errorf("blinded run %d is %+v", n, r)
		}
		runs[r.Instance]++
		if k.Instances[r.Instance].Class == NoFault {
			noFault++
		}
	}
	for i, n := range runs {
		if n != spec.Runs {
			t.Errorf("instance %d has %d blinded runs, want %d", i, n, spec.Runs)
		}
	}
	if noFault < 2 {
		t.Errorf("%d no-fault runs, want at least 2", noFault)
	}
	// Run order must not group an instance's runs: with 24 runs, the
	// chance that a shuffle leaves every pair adjacent is negligible.
	adjacent := 0
	for i := 1; i < len(k.Blinded); i++ {
		if k.Blinded[i].Instance == k.Blinded[i-1].Instance {
			adjacent++
		}
	}
	if adjacent == len(k.Blinded)/2 {
		t.Error("blinded runs are in instance order")
	}

	// Held-out: ABBA blocks per fault instance, none for no-fault.
	blocks := make(map[int]string)
	for _, r := range k.HeldOut {
		if k.Instances[r.Instance].Class == NoFault {
			t.Fatalf("held-out run %s pairs with a no-fault instance", r.ID)
		}
		blocks[r.Instance] += r.Arm[:1]
		if r.Arm == ArmBase && k.Fault(r).Class != NoFault {
			t.Errorf("base run %s plants %v", r.ID, k.Fault(r))
		}
	}
	if len(blocks) != faults {
		t.Errorf("%d instances have held-out runs, want %d", len(blocks), faults)
	}
	for i, arms := range blocks {
		if arms != strings.Repeat("bffb", spec.HeldOut/2) {
			t.Errorf("instance %d held-out arms %q, want ABBA", i, arms)
		}
	}
}

func TestPlantRejects(t *testing.T) {
	cmap := DefaultCauseMap()
	mod := func(f func(*Spec)) Spec {
		s := DefaultSpec()
		s.Classes = append([]ClassSpec(nil), s.Classes...)
		f(&s)
		return s
	}
	tests := []struct {
		name string
		seed uint64
		spec Spec
	}{
		{"short seed", MinSeed - 1, DefaultSpec()},
		{"one blinded run", testSeed, mod(func(s *Spec) { s.Runs = 1 })},
		{"odd held-out", testSeed, mod(func(s *Spec) { s.HeldOut = 3 })},
		{"count over choices", testSeed, mod(func(s *Spec) { s.Classes[0].Count = 4 })},
		{"repeated size", testSeed, mod(func(s *Spec) { s.Classes[0].Choices = []int64{5, 5} })},
		{"zero size", testSeed, mod(func(s *Spec) { s.Classes[0].Choices = []int64{0, 5} })},
		{"duplicate class", testSeed, mod(func(s *Spec) { s.Classes[1].Class = s.Classes[0].Class })},
		{"no-fault class", testSeed, mod(func(s *Spec) { s.Classes[0].Class = NoFault })},
		{"unknown class", testSeed, mod(func(s *Spec) { s.Classes[0].Class = "slow-disk" })},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := Plant(tt.seed, tt.spec, cmap); err == nil {
				t.Error("planted")
			}
		})
	}
	if _, err := Plant(MinSeed, DefaultSpec(), cmap); err != nil {
		t.Errorf("MinSeed refused: %v", err)
	}
}

func TestSeal(t *testing.T) {
	k := plantDefault(t, testSeed)
	dir := t.TempDir()
	digest, err := k.Seal(dir)
	if err != nil {
		t.Fatal(err)
	}
	keyPath := filepath.Join(dir, "sealed", "key.json")
	got, err := ReadKey(keyPath, digest)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, k) {
		t.Error("key read back differs")
	}
	if _, err := ReadKey(keyPath, ""); err == nil {
		t.Error("read a key with no recorded digest")
	}
	data, err := os.ReadFile(keyPath)
	if err != nil {
		t.Fatal(err)
	}
	edited := filepath.Join(t.TempDir(), "key.json")
	if err := os.WriteFile(edited, bytes.Replace(data, []byte(`"b001"`), []byte(`"b000"`), 1), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadKey(edited, digest); err == nil {
		t.Error("read a key edited after sealing")
	}
	order, err := os.ReadFile(filepath.Join(dir, "order.txt"))
	if err != nil {
		t.Fatal(err)
	}
	var want []string
	for _, r := range append(append([]Run(nil), k.Blinded...), k.HeldOut...) {
		want = append(want, r.ID)
		data, err := os.ReadFile(filepath.Join(dir, "sealed", "hooks", r.ID+".json"))
		if err != nil {
			t.Fatal(err)
		}
		var h Hook
		if err := json.Unmarshal(data, &h); err != nil {
			t.Fatal(err)
		}
		if h != HookFor(k.Fault(r)) {
			t.Errorf("run %s hook %+v, want %+v", r.ID, h, HookFor(k.Fault(r)))
		}
		if (h == Hook{}) != (k.Fault(r).Class == NoFault) {
			t.Errorf("run %s: hook %+v for %v", r.ID, h, k.Fault(r))
		}
	}
	if string(order) != strings.Join(want, "\n")+"\n" {
		t.Errorf("order.txt:\n%s", order)
	}
	// What the analysis receives holds nothing yet, and no token: the
	// sealed directory is outside it.
	leaks, err := CheckRuns(k, filepath.Join(dir, "blinded"))
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range leaks {
		if r.Files != 0 || len(r.Leaks) != 0 {
			t.Errorf("fresh run %s: %d files, leaks %v", r.Run, r.Files, r.Leaks)
		}
	}
	if _, err := k.Seal(dir); err == nil {
		t.Error("sealed over an existing key")
	}
}

func TestHookForEveryClass(t *testing.T) {
	seen := make(map[Hook]bool)
	for _, c := range Classes {
		h := HookFor(Fault{c, 7})
		if seen[h] {
			t.Errorf("class %s shares hook %+v", c, h)
		}
		seen[h] = true
	}
	if HookFor(Fault{Class: NoFault}) != (Hook{}) {
		t.Error("no-fault hook is not empty")
	}
}

func gz(s string) []byte {
	var b bytes.Buffer
	w := gzip.NewWriter(&b)
	w.Write([]byte(s))
	w.Close()
	return b.Bytes()
}

// TestCheckRunsLeak plants each kind of leak in one run's artifacts and
// checks that it, and only it, voids the run.
func TestCheckRunsLeak(t *testing.T) {
	k := plantDefault(t, testSeed)
	hook, err := json.Marshal(HookFor(Fault{DelayedKernel, 20_000}))
	if err != nil {
		t.Fatal(err)
	}
	clean := `{"step_id":12,"wall_ms":11.2,"graph_or_eager":"graph_hit","prompt_rows":0}`
	// Long enough that gzip encodes it rather than storing it, so only an
	// inflated search can find the label.
	gzipped := gz(strings.Repeat(clean, 50) + "span lazy_capture")
	if bytes.Contains(gzipped, []byte("lazy_capture")) {
		t.Fatal("gzip stored the label in the clear")
	}
	tests := []struct {
		name  string
		file  string
		data  []byte
		token string
	}{
		{"clean", "steps.jsonl", []byte(clean), ""},
		{"class name", "steps.jsonl", []byte(clean + `{"note":"Wrong chunk"}`), "wrong chunk"},
		{"no-fault label", "servebench.json", []byte(`{"arm":"no_fault"}`), "no_fault"},
		{"hook config copied", "config.json", hook, "faultbench"},
		{"hook env", "env.txt", []byte(HookEnv + "=/x/h.json"), strings.ToLower(HookEnv)},
		{"seed decimal", "manifest.json", []byte(fmt.Sprintf(`{"x":%d}`, uint64(testSeed))), fmt.Sprint(uint64(testSeed))},
		{"seed hex", "manifest.json", []byte(fmt.Sprintf(`{"x":"%x"}`, uint64(testSeed))), fmt.Sprintf("%x", uint64(testSeed))},
		{"gzip label", "trace.pb.gz", gzipped, "lazy_capture"},
		{"file name", "l2-neighbour.log", []byte(clean), "l2-neighbour"},
		{"empty run", "", nil, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			for _, r := range k.Blinded {
				os.MkdirAll(filepath.Join(dir, r.ID), 0o755)
				if r.ID != k.Blinded[3].ID {
					os.WriteFile(filepath.Join(dir, r.ID, "steps.jsonl"), []byte(clean), 0o644)
				}
			}
			if tt.file != "" {
				os.WriteFile(filepath.Join(dir, k.Blinded[3].ID, tt.file), tt.data, 0o644)
			}
			got, err := CheckRuns(k, dir)
			if err != nil {
				t.Fatal(err)
			}
			v := Voided(got)
			for _, r := range got {
				if r.Run != k.Blinded[3].ID {
					if r.Void() {
						t.Errorf("clean run %s void: %v", r.Run, r.Leaks)
					}
					continue
				}
				wantVoid := tt.token != "" || tt.file == ""
				if r.Void() != wantVoid || v[r.Run] != wantVoid {
					t.Fatalf("run %s void %v, want %v (leaks %v)", r.Run, r.Void(), wantVoid, r.Leaks)
				}
				if tt.token == "" {
					return
				}
				for _, l := range r.Leaks {
					if l.Token == tt.token {
						return
					}
				}
				t.Errorf("leaks %v do not name %q", r.Leaks, tt.token)
			}
		})
	}
}
