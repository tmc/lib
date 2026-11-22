package modelceiling

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"regexp"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// ShapeVersion is the version of the shape file format.
const ShapeVersion = 1

// The kinds of a [Group].
const (
	KindDense   = "dense"   // read once per step, whatever the batch size
	KindExperts = "experts" // only the experts the batch routes to are read
	KindHead    = "head"    // the output projection; counted as dense
)

// A Shape describes which of a checkpoint's tensors a decode step reads.
type Shape struct {
	Version int    `json:"version"`
	Name    string `json:"name"`
	// Residency, if set, is the residency a bandwidth record must have to
	// be applied to this model.
	Residency diag.Residency `json:"residency,omitempty"`
	Groups    []Group        `json:"groups"`
	// KV describes the reads of the KV history. It is nil for a shape
	// that is only ever evaluated at context zero.
	KV *KV `json:"kv,omitempty"`
}

// A Group is a set of tensors that one kernel class reads in a step.
type Group struct {
	Name string `json:"name"`
	Kind string `json:"kind"`
	// Op is the kernel class that reads the group, in the vocabulary of
	// the op rules a capture is analysed with.
	Op string `json:"op"`
	// Match is a regular expression over tensor names. A tensor belongs
	// to the first group that matches it.
	Match string `json:"match"`
	// Visits is how many times a step passes through the group's weights
	// per token. Zero means one.
	Visits int `json:"visits,omitempty"`
	// Experts and TopK are, for an experts group, the number of
	// equal-sized experts its bytes cover and how many of them each
	// sequence uses per visit.
	Experts int `json:"experts,omitempty"`
	TopK    int `json:"top_k,omitempty"`

	re *regexp.Regexp
}

// KV is the cost of reading the KV history.
type KV struct {
	Op string `json:"op"`
	// BytesPerPosition is the bytes one sequence reads from its history
	// per context position per token, summed over all layers and visits.
	BytesPerPosition uint64 `json:"bytes_per_position"`
}

// DecodeShape decodes and validates a shape. Unknown fields are an error.
func DecodeShape(data []byte) (*Shape, error) {
	var s Shape
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&s); err != nil {
		return nil, fmt.Errorf("modelceiling: decode shape: %w", err)
	}
	if err := s.validate(); err != nil {
		return nil, fmt.Errorf("modelceiling: shape: %w", err)
	}
	return &s, nil
}

func (s *Shape) validate() error {
	if s.Version != ShapeVersion {
		return fmt.Errorf("version %d, want %d", s.Version, ShapeVersion)
	}
	if s.Name == "" {
		return errors.New("no name")
	}
	switch s.Residency {
	case "", diag.DeviceResident, diag.HostPageTableResident:
	default:
		return fmt.Errorf("residency %q", s.Residency)
	}
	if len(s.Groups) == 0 {
		return errors.New("no groups")
	}
	seen := make(map[string]bool)
	for i := range s.Groups {
		g := &s.Groups[i]
		if g.Name == "" {
			return fmt.Errorf("group %d: no name", i)
		}
		if seen[g.Name] {
			return fmt.Errorf("duplicate group name %q", g.Name)
		}
		seen[g.Name] = true
		if g.Op == "" {
			return fmt.Errorf("group %q: no op", g.Name)
		}
		re, err := regexp.Compile(g.Match)
		if err != nil {
			return fmt.Errorf("group %q: match: %w", g.Name, err)
		}
		g.re = re
		if g.Visits == 0 {
			g.Visits = 1
		}
		if g.Visits < 1 {
			return fmt.Errorf("group %q: visits %d", g.Name, g.Visits)
		}
		switch g.Kind {
		case KindDense, KindHead:
			if g.Experts != 0 || g.TopK != 0 {
				return fmt.Errorf("group %q: experts and top_k are for kind %q, not %q", g.Name, KindExperts, g.Kind)
			}
		case KindExperts:
			if g.TopK < 1 || g.TopK > g.Experts {
				return fmt.Errorf("group %q: top_k %d of %d experts", g.Name, g.TopK, g.Experts)
			}
		default:
			return fmt.Errorf("group %q: unknown kind %q", g.Name, g.Kind)
		}
	}
	if s.KV != nil && s.KV.Op == "" {
		return errors.New("kv: no op")
	}
	return nil
}

// A Tensor is one checkpoint tensor's name and stored size in bytes.
type Tensor struct {
	Name  string
	Bytes uint64
}

// Tensors lists the tensors of the checkpoint at path, sorted by name:
// a safetensors file, or a directory that safetensors.OpenSharded accepts.
// It reads headers only.
func Tensors(path string) (tensors []Tensor, err error) {
	defer func() {
		if err != nil {
			tensors, err = nil, fmt.Errorf("modelceiling: read checkpoint: %w", err)
		}
	}()
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if fi.IsDir() {
		s, err := safetensors.OpenSharded(path)
		if err != nil {
			return nil, err
		}
		defer s.Close()
		for name := range s.Shard {
			info, ok := s.Info(name)
			if !ok {
				return nil, fmt.Errorf("tensor %q is in the index and in no file", name)
			}
			tensors = append(tensors, Tensor{Name: name, Bytes: uint64(info.Size)})
		}
	} else {
		f, err := safetensors.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		for _, info := range f.Tensors {
			tensors = append(tensors, Tensor{Name: info.Name, Bytes: uint64(info.Size)})
		}
	}
	slices.SortFunc(tensors, func(a, b Tensor) int { return cmp.Compare(a.Name, b.Name) })
	return tensors, nil
}

// A GroupSize is the tensors of a checkpoint that one group matched.
type GroupSize struct {
	Name    string `json:"name"`
	Kind    string `json:"kind"`
	Op      string `json:"op"`
	Tensors int    `json:"tensors"`
	Bytes   uint64 `json:"bytes"`
}

// A Bound is a shape joined to the tensor sizes of one checkpoint.
type Bound struct {
	Shape *Shape

	Tensors       int
	Bytes         uint64 // every tensor
	MatchedBytes  uint64 // tensors some group matched
	UnreadBytes   uint64 // Bytes - MatchedBytes
	UnreadTensors int

	// Groups is parallel to Shape.Groups.
	Groups []GroupSize
}

// Bind assigns each tensor to the first group that matches it. Tensors no
// group matches are counted as unread. It is an error for a group to match
// nothing, and for an experts group to hold bytes that do not divide evenly
// among its experts.
func (s *Shape) Bind(tensors []Tensor) (*Bound, error) {
	if len(tensors) == 0 {
		return nil, errors.New("modelceiling: bind: checkpoint has no tensors")
	}
	b := &Bound{Shape: s, Tensors: len(tensors), Groups: make([]GroupSize, len(s.Groups))}
	for i, g := range s.Groups {
		if g.re == nil {
			return nil, errors.New("modelceiling: bind: shape was not made by DecodeShape")
		}
		b.Groups[i] = GroupSize{Name: g.Name, Kind: g.Kind, Op: g.Op}
	}
	for _, t := range tensors {
		var err error
		if b.Bytes, err = add(b.Bytes, t.Bytes); err != nil {
			return nil, fmt.Errorf("modelceiling: bind: checkpoint bytes: %w", err)
		}
		i := slices.IndexFunc(s.Groups, func(g Group) bool { return g.re.MatchString(t.Name) })
		if i < 0 {
			b.UnreadTensors++
			b.UnreadBytes += t.Bytes
			continue
		}
		b.Groups[i].Tensors++
		b.Groups[i].Bytes += t.Bytes
		b.MatchedBytes += t.Bytes
	}
	for i, g := range b.Groups {
		if g.Tensors == 0 {
			return nil, fmt.Errorf("modelceiling: bind: group %q matches no tensor", g.Name)
		}
		if n := uint64(s.Groups[i].Experts); g.Kind == KindExperts && g.Bytes%n != 0 {
			return nil, fmt.Errorf("modelceiling: bind: experts group %q holds %d bytes, which do not divide among %d experts: its pattern also matches a tensor that is not an expert, such as a router or a bias", g.Name, g.Bytes, n)
		}
	}
	return b, nil
}
