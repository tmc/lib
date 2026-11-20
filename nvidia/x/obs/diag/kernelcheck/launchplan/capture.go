package launchplan

import (
	"bufio"
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/tmc/lib/nvidia/internal/cudainject/journal"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// A Capture is what the agent wrote for one process: its plan lines, the
// parameter images of its launches, its kernels' names, and its modules.
type Capture struct {
	Dir     string
	Lines   []Line
	Args    map[uint32]*ArgImage // by correlation
	Kernels map[uint32]string    // kernel name by correlation
	Modules map[string]*Module   // by sha256
	Entries map[string][]*Module // modules declaring each entry
}

// A Line is one line of plan.jsonl.
type Line struct {
	Seq         int64     `json:"seq"`
	Op          string    `json:"op"`
	Correlation uint32    `json:"correlation"`
	CBID        uint32    `json:"cbid"`
	Ptr         uint64    `json:"ptr"`
	Bytes       uint64    `json:"bytes"`
	Kind        string    `json:"kind"`
	Dir         string    `json:"dir"`
	Dst         uint64    `json:"dst"`
	Src         uint64    `json:"src"`
	Stream      uint64    `json:"stream"`
	Hex         string    `json:"hex"`
	Host        string    `json:"host"`
	Width       int       `json:"width"`
	Value       int64     `json:"value"`
	Attr        int       `json:"attr"`
	Count       uint64    `json:"count"`
	Function    uint64    `json:"function"`
	Grid        [3]uint32 `json:"grid"`
	Block       [3]uint32 `json:"block"`
	Smem        uint32    `json:"smem"`
	Attrs       []struct {
		ID  int    `json:"id"`
		Hex string `json:"hex"`
	} `json:"attrs"`
	What   string `json:"what"`
	Result int    `json:"result"`
	Lost   uint64 `json:"lost"`
}

// An ArgImage is one launch's parameter bytes and layout, from the agent's
// kind 14 records.
type ArgImage struct {
	Image  []byte
	Params []ParamSpan
	Absent string
	Size   int
}

// A Module is one module image the process loaded.
type Module struct {
	SHA256 string // "sha256:<hex>"
	Path   string
	Bytes  []byte
	Layout map[string][]ParamSpan // entry → parameter layout
}

// ReadCapture reads the agent's output for one process directory.
func ReadCapture(dir string) (*Capture, error) {
	c := &Capture{
		Dir:     dir,
		Args:    map[uint32]*ArgImage{},
		Kernels: map[uint32]string{},
		Modules: map[string]*Module{},
		Entries: map[string][]*Module{},
	}
	if err := c.readLines(filepath.Join(dir, "plan.jsonl")); err != nil {
		return nil, err
	}
	rec, err := journal.Recover(filepath.Join(dir, "capture.journal"), wire.Limits{})
	if err != nil {
		return nil, err
	}
	if !rec.Complete {
		return nil, errors.New("journal is truncated")
	}
	parts := map[uint32][]argPart{}
	for _, r := range rec.Records {
		switch r.Kind {
		case wire.KindArgs:
			var p argPart
			if err := json.Unmarshal(r.Payload, &p); err != nil {
				return nil, fmt.Errorf("args record: %w", err)
			}
			if p.Kind == "args" {
				parts[p.Correlation] = append(parts[p.Correlation], p)
			}
		case wire.KindActivity:
			var a struct {
				Subtype     string `json:"subtype"`
				Name        string `json:"name"`
				Correlation uint32 `json:"correlation"`
			}
			if err := json.Unmarshal(r.Payload, &a); err != nil {
				return nil, fmt.Errorf("activity record: %w", err)
			}
			if a.Subtype == "kernel" {
				c.Kernels[a.Correlation] = a.Name
			}
		case wire.KindModule:
			var m struct {
				File   string `json:"module_file"`
				Stored bool   `json:"module_stored"`
				SHA256 string `json:"module_sha256"`
			}
			if err := json.Unmarshal(r.Payload, &m); err != nil {
				return nil, fmt.Errorf("module record: %w", err)
			}
			if !m.Stored {
				continue
			}
			if err := c.addModule(filepath.Join(dir, "modules", m.File), "sha256:"+m.SHA256); err != nil {
				return nil, err
			}
		}
	}
	for corr, ps := range parts {
		img, err := stitch(ps)
		if err != nil {
			return nil, fmt.Errorf("correlation %d: %w", corr, err)
		}
		c.Args[corr] = img
	}
	return c, nil
}

func (c *Capture) readLines(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<30)
	ended := false
	for sc.Scan() {
		var l Line
		if err := json.Unmarshal(sc.Bytes(), &l); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		switch l.Op {
		case "config":
			continue
		case "end":
			if l.Lost != 0 {
				return fmt.Errorf("%s: agent lost %d plan lines", path, l.Lost)
			}
			ended = true
			continue
		}
		if l.Seq != int64(len(c.Lines)) {
			return fmt.Errorf("%s: line seq %d, want %d", path, l.Seq, len(c.Lines))
		}
		c.Lines = append(c.Lines, l)
	}
	if err := sc.Err(); err != nil {
		return err
	}
	if !ended {
		return fmt.Errorf("%s: no end line; the process did not finalize", path)
	}
	return nil
}

func (c *Capture) addModule(path, digest string) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if got := sha256hex(b); got != digest {
		return fmt.Errorf("module %s: digest %s, record says %s", path, got, digest)
	}
	if _, ok := c.Modules[digest]; ok {
		return nil
	}
	m := &Module{SHA256: digest, Path: path, Bytes: b}
	layout, err := ModuleLayout(b)
	if err != nil {
		return fmt.Errorf("module %s: %w", path, err)
	}
	m.Layout = layout
	c.Modules[digest] = m
	for name := range layout {
		c.Entries[name] = append(c.Entries[name], m)
	}
	return nil
}

// ModuleLayout reads every entry's parameter layout from a module image.
func ModuleLayout(cubin []byte) (map[string][]ParamSpan, error) {
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("open cubin: %w", err)
	}
	defer ef.Close()
	ks, err := elfinspect.Kernels(ef)
	if err != nil {
		return nil, fmt.Errorf("read .nv.info: %w", err)
	}
	out := map[string][]ParamSpan{}
	for _, k := range ks {
		var spans []ParamSpan
		for _, p := range k.Params {
			spans = append(spans, ParamSpan{Offset: int(p.Offset), Size: int(p.Size)})
		}
		sort.Slice(spans, func(i, j int) bool { return spans[i].Offset < spans[j].Offset })
		out[k.Name] = spans
	}
	return out, nil
}

type argPart struct {
	Kind        string `json:"kind"`
	Correlation uint32 `json:"correlation"`
	Path        string `json:"path"`
	Size        int    `json:"size"`
	FullSize    int    `json:"full_size"`
	Params      []struct {
		Offset int `json:"offset"`
		Size   int `json:"size"`
	} `json:"params"`
	Absent string `json:"absent"`
	Part   int    `json:"part"`
	Offset int    `json:"offset"`
	Hex    string `json:"hex"`
	Last   bool   `json:"last"`
}

func stitch(ps []argPart) (*ArgImage, error) {
	sort.Slice(ps, func(i, j int) bool { return ps[i].Part < ps[j].Part })
	if ps[0].Part != 0 {
		return nil, errors.New("args record has no first part")
	}
	head := ps[0]
	img := &ArgImage{Absent: head.Absent, Size: head.Size}
	if head.Path != "params" {
		img.Absent = "path_" + head.Path
	}
	if head.Size != head.FullSize && img.Absent == "" {
		img.Absent = "truncated"
	}
	for _, p := range head.Params {
		img.Params = append(img.Params, ParamSpan{Offset: p.Offset, Size: p.Size})
	}
	var buf []byte
	for i, p := range ps {
		if p.Part != i {
			return nil, fmt.Errorf("args part %d missing", i)
		}
		if p.Offset != len(buf) {
			return nil, fmt.Errorf("args part %d at offset %d, have %d bytes", i, p.Offset, len(buf))
		}
		b, err := hex.DecodeString(p.Hex)
		if err != nil {
			return nil, err
		}
		buf = append(buf, b...)
		if p.Last != (i == len(ps)-1) {
			return nil, fmt.Errorf("args part %d: last=%v", i, p.Last)
		}
	}
	if len(buf) != head.Size {
		return nil, fmt.Errorf("args image %d bytes, size %d", len(buf), head.Size)
	}
	img.Image = buf
	return img, nil
}
