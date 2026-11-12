package kernelbudget

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// icachePath is a stand-in for the device topology record that
// nvidia/x/cudaprobe/smtopology writes (commit 09b201f70, not yet
// landed): the fields of that record the budget reads, with the
// record's names and values, copied from the probe's GB10 record, whose
// sha256 is recordSHA256. TestTopologyStandIn checks it against that
// record when given it. A target no device covers has no measured
// sharing, and stage rows are not judged there; nothing is borrowed from
// another device.
const icachePath = "testdata/smtopology.json"

// recordSHA256 is the sha256 of the record icachePath was copied from.
const recordSHA256 = "4a8d77b49b6f85ddf53685da6b39e62cbfeb67a93f319e6f6e7dee05906ff882"

var topologyRecord = flag.String("smtopology-record", "", "check the stand-in topology record against the smtopology record `file`")

// The record's names for what the budget reads.
const (
	icacheResource = "instruction cache"

	// icacheLevel is the capacity level: SMs in one set slow each other
	// when their blocks together exceed one cache. The record's weaker
	// pair level is at its threshold and differs between runs; the
	// budget does not use it.
	icacheLevel = "icache-100+100"

	// icacheLimit is the limit the knee is read from.
	icacheLimit = "the victim's weakest coupled interferer at the widest level"
)

// targetsOf maps the architecture a topology record reports, which the
// driver gives without a feature suffix, to the compile targets that run
// on it.
var targetsOf = map[string][]string{
	"sm_121": {"sm_121", "sm_121a"},
}

// A topology is the part of an smtopology record the budget reads, with
// the record's field names; decoding rejects any other field.
type topology struct {
	Version int              `json:"version"`
	Devices []topologyDevice `json:"devices"`
}

type topologyDevice struct {
	Index  int `json:"index"`
	Device struct {
		Name         string `json:"name"`
		Architecture string `json:"architecture"`
		SMs          int    `json:"sms"`
	} `json:"device"`
	Placement struct {
		BlockOrder []int `json:"block_order"`
	} `json:"placement"`
	Resources []topologyResource `json:"resources"`
}

type topologyResource struct {
	Name   string `json:"name"`
	Levels []struct {
		Level string  `json:"level"`
		Sets  [][]int `json:"sets"`
	} `json:"levels"`
	Limits []topologyLimit `json:"limits"`
}

type topologyLimit struct {
	What             string `json:"what"`
	UncoupledAtBytes int    `json:"uncoupled_at_bytes"`
	CoupledAtBytes   int    `json:"coupled_at_bytes"`
	Ratios           []struct {
		FootprintBytes int `json:"footprint_bytes"`
		KernelBytes    int `json:"kernel_bytes"`
	} `json:"ratios"`
}

// readTopology reads a stand-in topology record strictly.
func readTopology(path string) (*topology, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var t topology
	if err := dec.Decode(&t); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if t.Version != 1 {
		return nil, fmt.Errorf("%s: version %d, want 1", path, t.Version)
	}
	return &t, nil
}

// icache returns td's instruction cache sharing. The knee is the limit's
// uncoupled and coupled footprints converted to text bytes, the census's
// rule, by the limit's own ratios.
func (td *topologyDevice) icache() (icacheDevice, error) {
	d := icacheDevice{Device: td.Device.Name, SMs: td.Device.SMs, BlockOrder: td.Placement.BlockOrder}
	d.Archs = targetsOf[td.Device.Architecture]
	if d.Archs == nil {
		return d, fmt.Errorf("architecture %q maps to no compile target", td.Device.Architecture)
	}
	i := slices.IndexFunc(td.Resources, func(r topologyResource) bool { return r.Name == icacheResource })
	if i < 0 {
		return d, fmt.Errorf("no %q resource", icacheResource)
	}
	r := td.Resources[i]
	for _, l := range r.Levels {
		if l.Level == icacheLevel {
			d.Groups = l.Sets
		}
	}
	if d.Groups == nil {
		return d, fmt.Errorf("no %q level", icacheLevel)
	}
	for _, lim := range r.Limits {
		if lim.What != icacheLimit {
			continue
		}
		for _, x := range lim.Ratios {
			switch x.FootprintBytes {
			case lim.UncoupledAtBytes:
				d.Knee.Clean = x.KernelBytes
			case lim.CoupledAtBytes:
				d.Knee.Penalized = x.KernelBytes
			}
		}
	}
	if d.Knee.Clean == 0 || d.Knee.Penalized == 0 {
		return d, fmt.Errorf("no %q limit with kernel bytes at its uncoupled and coupled footprints", icacheLimit)
	}
	return d, nil
}

// TestTopologyStandIn checks the stand-in against the smtopology record
// it was copied from: the record's sha256, and every value of the
// stand-in present and equal in the record. Without -smtopology-record
// it cannot, and says so.
func TestTopologyStandIn(t *testing.T) {
	if *topologyRecord == "" {
		t.Skipf("NOT COMPUTED: the stand-in %s is unchecked against the smtopology record; pass -smtopology-record=FILE, the record with sha256 %s", icachePath, recordSHA256)
	}
	data, err := os.ReadFile(*topologyRecord)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != recordSHA256 {
		t.Errorf("%s has sha256 %s; the stand-in cites %s: recheck the stand-in and update recordSHA256", *topologyRecord, got, recordSHA256)
	}
	var rec any
	if err := json.Unmarshal(data, &rec); err != nil {
		t.Fatal(err)
	}
	stand, err := os.ReadFile(icachePath)
	if err != nil {
		t.Fatal(err)
	}
	var sub any
	if err := json.Unmarshal(stand, &sub); err != nil {
		t.Fatal(err)
	}
	if err := within(sub, rec, "record"); err != nil {
		t.Errorf("%s is not a subset of %s: %v", icachePath, *topologyRecord, err)
	}
}

// identity are the fields that identify an element of a record's list of
// objects, in the order within tries them.
var identity = []string{"index", "name", "level", "what", "footprint_bytes"}

// within reports whether sub is a part of v: every field of an object in
// v with an equal or containing value, each object of a list matched to
// the element of v's list with the same identity field, and every other
// value equal.
func within(sub, v any, at string) error {
	switch s := sub.(type) {
	case map[string]any:
		m, ok := v.(map[string]any)
		if !ok {
			return fmt.Errorf("%s: object, record has %T", at, v)
		}
		for _, k := range sortedKeys(s) {
			x, ok := m[k]
			if !ok {
				return fmt.Errorf("%s.%s: not in the record", at, k)
			}
			if err := within(s[k], x, at+"."+k); err != nil {
				return err
			}
		}
		return nil
	case []any:
		l, ok := v.([]any)
		if !ok {
			return fmt.Errorf("%s: list, record has %T", at, v)
		}
		if len(s) == 0 || !isObject(s[0]) {
			if !reflect.DeepEqual(s, l) {
				return fmt.Errorf("%s: %v, record has %v", at, s, l)
			}
			return nil
		}
		for i, e := range s {
			o := e.(map[string]any)
			key := ""
			for _, k := range identity {
				if _, ok := o[k]; ok {
					key = k
					break
				}
			}
			if key == "" {
				return fmt.Errorf("%s[%d]: no identity field among %q", at, i, identity)
			}
			j := slices.IndexFunc(l, func(x any) bool {
				xo, ok := x.(map[string]any)
				return ok && reflect.DeepEqual(xo[key], o[key])
			})
			if j < 0 {
				return fmt.Errorf("%s[%s=%v]: not in the record", at, key, o[key])
			}
			if err := within(e, l[j], fmt.Sprintf("%s[%s=%v]", at, key, o[key])); err != nil {
				return err
			}
		}
		return nil
	default:
		if !reflect.DeepEqual(sub, v) {
			return fmt.Errorf("%s: %v, record has %v", at, sub, v)
		}
		return nil
	}
}

func isObject(v any) bool { _, ok := v.(map[string]any); return ok }

// TestReadICache checks what the budget reads from the stand-in: the
// driver's "sm_121" covers the sm_121 and sm_121a targets through
// targetsOf, not by name, and the knee is in text bytes, the census's
// rule, not the probe's block code bytes.
func TestReadICache(t *testing.T) {
	devs, err := readICache(icachePath)
	if err != nil {
		t.Fatal(err)
	}
	if len(devs) != 1 {
		t.Fatalf("%d devices, want 1", len(devs))
	}
	d := devs[0]
	if !slices.Equal(d.Archs, []string{"sm_121", "sm_121a"}) {
		t.Errorf("archs %q, want sm_121 and sm_121a", d.Archs)
	}
	if d.Knee.Clean != 129664 || d.Knee.Penalized != 131840 {
		t.Errorf("knee %d / %d, want 129664 / 131840 text bytes", d.Knee.Clean, d.Knee.Penalized)
	}
	if len(d.Groups) != 4 {
		t.Errorf("%d groups, want 4", len(d.Groups))
	}

	data, err := os.ReadFile(icachePath)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name, old, new, want string
	}{
		{"unknown architecture", `"sm_121"`, `"sm_999"`, `architecture "sm_999" maps to no compile target`},
		{"pair level only", `"icache-100+100"`, `"icache-56+56"`, `no "icache-100+100" level`},
		{"unknown field", `"sms": 48`, `"sms": 48, "smz": 1`, `unknown field "smz"`},
		{"no kernel bytes at the knee", `"footprint_bytes": 126848`, `"footprint_bytes": 126849`, "kernel bytes"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			bad := bytes.Replace(data, []byte(tt.old), []byte(tt.new), 1)
			if bytes.Equal(bad, data) {
				t.Fatalf("%q not in %s", tt.old, icachePath)
			}
			path := filepath.Join(t.TempDir(), "smtopology.json")
			if err := os.WriteFile(path, bad, 0o666); err != nil {
				t.Fatal(err)
			}
			_, err := readICache(path)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("readICache = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

// TestWithin checks the subset relation TestTopologyStandIn relies on.
func TestWithin(t *testing.T) {
	const rec = `{"a": 1, "b": [1, 2], "l": [{"name": "x", "v": 1, "w": 2}, {"name": "y", "v": 3}]}`
	tests := []struct {
		sub string
		ok  bool
	}{
		{`{"a": 1}`, true},
		{`{"l": [{"name": "y", "v": 3}, {"name": "x", "w": 2}]}`, true},
		{`{"a": 2}`, false},
		{`{"c": 1}`, false},
		{`{"b": [2, 1]}`, false},
		{`{"b": [1]}`, false},
		{`{"l": [{"name": "z"}]}`, false},
		{`{"l": [{"name": "x", "v": 2}]}`, false},
		{`{"l": [{"v": 1}]}`, false},
	}
	var r any
	if err := json.Unmarshal([]byte(rec), &r); err != nil {
		t.Fatal(err)
	}
	for _, tt := range tests {
		var s any
		if err := json.Unmarshal([]byte(tt.sub), &s); err != nil {
			t.Fatal(err)
		}
		if err := within(s, r, "record"); (err == nil) != tt.ok {
			t.Errorf("within(%s) = %v, want ok %v", tt.sub, err, tt.ok)
		}
	}
}
