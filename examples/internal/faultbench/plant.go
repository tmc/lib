package faultbench

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"strings"

	"github.com/tmc/lib/nvidia/x/blindeval"
)

// A Class is a kind of planted fault.
type Class string

// The fault classes. Each class's Fault.Size is in the unit given here.
const (
	// DelayedKernel adds a busy loop of Size nanoseconds to every launch
	// of one existing kernel, so no new kernel name appears.
	DelayedKernel Class = "delayed-kernel"
	// LazyCapture removes the decode graph bucket of Size rows from the
	// warm set, so steps of that size capture on first use.
	LazyCapture Class = "lazy-capture"
	// ExtraSync adds a host-device synchronize to every Size-th step.
	ExtraSync Class = "extra-sync"
	// L2Neighbour runs a separate process on the same GPU that streams
	// over a buffer of Size MiB.
	L2Neighbour Class = "l2-neighbour"
	// WrongChunk caps the prompt rows of every step at Size, below the
	// tuned 512.
	WrongChunk Class = "wrong-chunk"
	// NoFault plants nothing. Its Size is 0.
	NoFault Class = "no-fault"
)

// Classes lists the fault classes in a fixed order, NoFault last.
var Classes = []Class{DelayedKernel, LazyCapture, ExtraSync, L2Neighbour, WrongChunk, NoFault}

func knownClass(c Class) bool {
	for _, k := range Classes {
		if k == c {
			return true
		}
	}
	return false
}

// A Fault is one planted fault: a class and a size in the class's unit.
type Fault struct {
	Class Class `json:"class"`
	Size  int64 `json:"size,omitempty"`
}

func (f Fault) String() string {
	if f.Class == NoFault {
		return string(f.Class)
	}
	return fmt.Sprintf("%s/%d", f.Class, f.Size)
}

// A ClassSpec asks for Count instances of Class, with sizes drawn without
// replacement from Choices.
type ClassSpec struct {
	Class   Class   `json:"class"`
	Count   int     `json:"count"`
	Choices []int64 `json:"choices"`
}

// A Spec says what to plant.
type Spec struct {
	Classes []ClassSpec `json:"classes"`
	// NoFault is the number of instances with nothing planted.
	NoFault int `json:"no_fault"`
	// Runs is the number of blinded runs of each instance.
	Runs int `json:"runs"`
	// HeldOut is the number of held-out runs per arm, fault and base, for
	// each fault instance. They run in ABBA blocks, so it is even.
	HeldOut int `json:"held_out"`
}

// DefaultSpec returns the L4 benchmark: two sizes of each of the five
// fault classes, two no-fault instances, two blinded runs of each and two
// held-out runs per arm. The tuned prompt rows per step are 512
// (serve.prefill_rows, serve.prompt_rows_per_step); a larger cap would
// change nothing, since serving allocates 512 rows. The L4's L2 is 48 MiB.
func DefaultSpec() Spec {
	return Spec{
		Classes: []ClassSpec{
			{DelayedKernel, 2, []int64{5_000, 20_000, 80_000}},
			{LazyCapture, 2, []int64{4, 8, 16}},
			{ExtraSync, 2, []int64{1, 4, 16}},
			{L2Neighbour, 2, []int64{24, 48, 96}},
			{WrongChunk, 2, []int64{64, 128, 256}},
		},
		NoFault: 2,
		Runs:    2,
		HeldOut: 2,
	}
}

func (s Spec) validate() error {
	seen := make(map[Class]bool)
	for _, c := range s.Classes {
		if !knownClass(c.Class) || c.Class == NoFault {
			return fmt.Errorf("spec: unknown fault class %q", c.Class)
		}
		if seen[c.Class] {
			return fmt.Errorf("spec: class %s listed twice", c.Class)
		}
		seen[c.Class] = true
		if c.Count < 1 || c.Count > len(c.Choices) {
			return fmt.Errorf("spec: class %s: count %d with %d size choices", c.Class, c.Count, len(c.Choices))
		}
		sizes := make(map[int64]bool)
		for _, v := range c.Choices {
			if v <= 0 || sizes[v] {
				return fmt.Errorf("spec: class %s: size choice %d is not positive or is repeated", c.Class, v)
			}
			sizes[v] = true
		}
	}
	if s.NoFault < 0 {
		return fmt.Errorf("spec: negative no-fault count")
	}
	if s.Runs < 2 {
		return fmt.Errorf("spec: %d blinded runs per instance, need at least 2", s.Runs)
	}
	if s.HeldOut < 2 || s.HeldOut%2 != 0 {
		return fmt.Errorf("spec: %d held-out runs per arm, need an even number of at least 2", s.HeldOut)
	}
	return nil
}

// Arms of a held-out run.
const (
	ArmBase  = "base"
	ArmFault = "fault"
)

// A Run is one serving run. Its ID reveals nothing about its fault.
type Run struct {
	ID string `json:"id"`
	// Instance indexes Key.Instances. A held-out base run carries the
	// instance it is paired with but plants nothing.
	Instance int    `json:"instance"`
	Arm      string `json:"arm,omitempty"` // held-out runs only
}

// KeySchema is the schema of a sealed key.
const KeySchema = "faultbench-key/v1"

// A Key is the sealed answer of a benchmark. Nothing in it may reach the
// analysis.
type Key struct {
	Schema string `json:"schema"`
	Seed   uint64 `json:"seed"`
	Spec   Spec   `json:"spec"`
	// CauseMapSHA256 is the digest of the cause map frozen at planting.
	// Score refuses any other map.
	CauseMapSHA256 string  `json:"cause_map_sha256"`
	Instances      []Fault `json:"instances"`
	// Blinded lists the analysed runs in execution order.
	Blinded []Run `json:"blinded"`
	// HeldOut lists the effect-measurement runs in execution order, in
	// ABBA blocks of base and fault per fault instance. They are never
	// analysed.
	HeldOut []Run `json:"held_out"`
}

// MinSeed is the smallest seed Plant accepts. A seed of fewer than 13
// decimal digits could occur by chance in a trace full of numbers, where
// the leak search would find it.
const MinSeed = 1_000_000_000_000

// pcgStream is the second PCG word; with the seed it fixes every draw.
const pcgStream = 0x6661756c7462656e // "faultben"

// Plant draws a benchmark from seed: the size of each instance, the order
// of the blinded runs and the order of the held-out blocks. The same seed,
// spec and cause map give the same key.
func Plant(seed uint64, spec Spec, cmap *CauseMap) (*Key, error) {
	if seed < MinSeed {
		return nil, fmt.Errorf("plant: seed %d has fewer than 13 digits", seed)
	}
	if err := spec.validate(); err != nil {
		return nil, fmt.Errorf("plant: %w", err)
	}
	r := rand.New(rand.NewPCG(seed, pcgStream))
	k := &Key{Schema: KeySchema, Seed: seed, Spec: spec, CauseMapSHA256: cmap.SHA256}
	for _, c := range spec.Classes {
		choices := append([]int64(nil), c.Choices...)
		shuffle(r, len(choices), func(i, j int) { choices[i], choices[j] = choices[j], choices[i] })
		for _, size := range choices[:c.Count] {
			k.Instances = append(k.Instances, Fault{c.Class, size})
		}
	}
	for range spec.NoFault {
		k.Instances = append(k.Instances, Fault{Class: NoFault})
	}

	var blinded []int
	for i := range k.Instances {
		for range spec.Runs {
			blinded = append(blinded, i)
		}
	}
	shuffle(r, len(blinded), func(i, j int) { blinded[i], blinded[j] = blinded[j], blinded[i] })
	for n, inst := range blinded {
		k.Blinded = append(k.Blinded, Run{ID: fmt.Sprintf("b%03d", n+1), Instance: inst})
	}

	var faults []int
	for i, f := range k.Instances {
		if f.Class != NoFault {
			faults = append(faults, i)
		}
	}
	shuffle(r, len(faults), func(i, j int) { faults[i], faults[j] = faults[j], faults[i] })
	for _, inst := range faults {
		for range spec.HeldOut / 2 {
			for _, arm := range []string{ArmBase, ArmFault, ArmFault, ArmBase} {
				k.HeldOut = append(k.HeldOut, Run{ID: fmt.Sprintf("h%03d", len(k.HeldOut)+1), Instance: inst, Arm: arm})
			}
		}
	}
	return k, nil
}

// shuffle is a Fisher-Yates shuffle whose draws are fixed by r's PCG
// state alone, so a key can be rebuilt from its seed whatever the Go
// release's rand.Shuffle does.
func shuffle(r *rand.Rand, n int, swap func(i, j int)) {
	for i := n - 1; i > 0; i-- {
		swap(i, int(uintn(r, uint64(i+1))))
	}
}

// uintn returns a uniform value in [0, n) by rejection.
func uintn(r *rand.Rand, n uint64) uint64 {
	limit := -n % n // 2^64 mod n
	for {
		if v := r.Uint64(); v >= limit {
			return v % n
		}
	}
}

// Fault returns the fault a run plants: nothing for a held-out base run.
func (k *Key) Fault(run Run) Fault {
	if run.Arm == ArmBase {
		return Fault{Class: NoFault}
	}
	return k.Instances[run.Instance]
}

// HookEnv is the environment variable through which a faultbench build
// of llama-infer reads its run's Hook file.
const HookEnv = "LLAMA_INFER_FAULTBENCH"

// A Hook is the configuration a run's fault hooks read. Every run gets
// one, empty for no fault, so its presence says nothing. Its field names
// are leak tokens: an artifact that holds one is void.
type Hook struct {
	SpinNanos    int64 `json:"faultbench_spin_ns,omitempty"`
	DropBucket   int64 `json:"faultbench_drop_bucket,omitempty"`
	SyncEvery    int64 `json:"faultbench_sync_every,omitempty"`
	NeighbourMiB int64 `json:"faultbench_neighbour_mib,omitempty"`
	ChunkRows    int64 `json:"faultbench_chunk_rows,omitempty"`
}

// HookFor returns the hook configuration that plants f.
func HookFor(f Fault) Hook {
	var h Hook
	switch f.Class {
	case DelayedKernel:
		h.SpinNanos = f.Size
	case LazyCapture:
		h.DropBucket = f.Size
	case ExtraSync:
		h.SyncEvery = f.Size
	case L2Neighbour:
		h.NeighbourMiB = f.Size
	case WrongChunk:
		h.ChunkRows = f.Size
	}
	return h
}

// hookNames returns HookEnv and the JSON names of Hook's fields.
func hookNames() []string {
	names := []string{HookEnv}
	t := reflect.TypeFor[Hook]()
	for i := range t.NumField() {
		name, _, _ := strings.Cut(t.Field(i).Tag.Get("json"), ",")
		names = append(names, name)
	}
	return names
}

// Seal writes the benchmark under dir:
//
//	sealed/key.json        the key
//	sealed/hooks/ID.json   each run's Hook
//	blinded/ID/            an empty artifact directory per analysed run
//	heldout/ID/            an empty artifact directory per held-out run
//	order.txt              run IDs in execution order, one per line
//
// The analysis is given dir/blinded and nothing else. Seal returns the
// key's digest, which is recorded before any run: ReadKey refuses a key
// with any other. Seal refuses a dir that already holds a key.
func (k *Key) Seal(dir string) (string, error) {
	sealed := filepath.Join(dir, "sealed")
	if _, err := os.Stat(filepath.Join(sealed, "key.json")); err == nil {
		return "", fmt.Errorf("seal: %s already holds a key", dir)
	}
	if err := os.MkdirAll(filepath.Join(sealed, "hooks"), 0o700); err != nil {
		return "", fmt.Errorf("seal: %w", err)
	}
	var order bytes.Buffer
	runs := []struct {
		sub  string
		list []Run
	}{{"blinded", k.Blinded}, {"heldout", k.HeldOut}}
	for _, rs := range runs {
		for _, run := range rs.list {
			if err := os.MkdirAll(filepath.Join(dir, rs.sub, run.ID), 0o755); err != nil {
				return "", fmt.Errorf("seal: %w", err)
			}
			if err := writeJSON(filepath.Join(sealed, "hooks", run.ID+".json"), HookFor(k.Fault(run))); err != nil {
				return "", fmt.Errorf("seal: %w", err)
			}
			fmt.Fprintln(&order, run.ID)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "order.txt"), order.Bytes(), 0o644); err != nil {
		return "", fmt.Errorf("seal: %w", err)
	}
	data, err := json.MarshalIndent(k, "", "\t")
	if err != nil {
		return "", fmt.Errorf("seal: %w", err)
	}
	return blindeval.Seal(filepath.Join(sealed, "key.json"), append(data, '\n'))
}

func writeJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "\t")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(data, '\n'), 0o600)
}

// ReadKey reads and checks the sealed key at path, whose digest Seal
// returned.
func ReadKey(path, digest string) (*Key, error) {
	data, err := blindeval.Open(path, digest)
	if err != nil {
		return nil, fmt.Errorf("read key: %w", err)
	}
	var k Key
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&k); err != nil {
		return nil, fmt.Errorf("decode key %s: %w", path, err)
	}
	if _, err := d.Token(); err != io.EOF {
		return nil, fmt.Errorf("decode key %s: trailing data", path)
	}
	if k.Schema != KeySchema {
		return nil, fmt.Errorf("key %s: schema %q, want %q", path, k.Schema, KeySchema)
	}
	seen := make(map[string]bool)
	for _, run := range append(append([]Run(nil), k.Blinded...), k.HeldOut...) {
		if run.ID == "" || seen[run.ID] || run.Instance < 0 || run.Instance >= len(k.Instances) {
			return nil, fmt.Errorf("key %s: bad run %+v", path, run)
		}
		seen[run.ID] = true
	}
	return &k, nil
}
