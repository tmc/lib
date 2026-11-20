package budget

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
)

// A record is one unit compiled for one target.
type record struct {
	Unit   string   `json:"unit"`
	Arch   string   `json:"arch"`
	Flags  []string `json:"flags"`
	Source string   `json:"source_sha256"` // of the compiled text; see unit.digest

	// NVRTC is the release of the NVRTC that compiled an NVRTC unit, as
	// nvrtcVersion reports it: "13.5".
	NVRTC string `json:"nvrtc,omitempty"`

	// PTXAS is ptxas -v's report, from its first line on, without the
	// compile-time lines: each function's registers, stack frame, spills
	// and static shared memory.
	PTXAS []string `json:"ptxas,omitempty"`

	// Smem is the dynamic shared memory each entry's launcher requests.
	Smem map[string]int `json:"dynamic_shared_mem,omitempty"`

	// Extern says, for every entry function of the PTX that ptxas
	// assembled, whether the entry uses dynamic shared memory: whether
	// it, or a function it calls, refers to an .extern .shared array
	// (see ptxDynamicShared).
	Extern map[string]bool `json:"extern_shared,omitempty"`

	// Text is the text bytes of every function in the cubin, the size of
	// its .text section (cudacompilecheck.TextBytes).
	Text map[string]int `json:"text_bytes,omitempty"`

	SASS string `json:"sass_sha256,omitempty"` // of nvdisasm -c output

	// Error is the compiler's refusal, if it refused the unit.
	Error string `json:"error,omitempty"`

	// Image is where the unit was compiled, when that is not where the
	// header says: a unit recorded with -record-units on a host with
	// the census toolkit installed (testdata/native_gen.sh), merged
	// into a census the image recorded. The toolkit must be the
	// header's either way.
	Image string `json:"image,omitempty"`
}

// A header is the first line of the census.
type header struct {
	Toolkit string `json:"toolkit"` // nvcc's release line
	Image   string `json:"image"`   // where it ran
}

func (r *record) key() string { return r.Unit + "@" + r.Arch }

// readCensus reads a census file, keyed by unit@arch.
func readCensus(path string) (*header, map[string]*record, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	return readCensusData(path, data)
}

func readCensusData(path string, data []byte) (*header, map[string]*record, error) {
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(nil, 64<<20)
	var h *header
	recs := make(map[string]*record)
	for n := 1; sc.Scan(); n++ {
		dec := json.NewDecoder(bytes.NewReader(sc.Bytes()))
		dec.DisallowUnknownFields()
		if h == nil {
			h = new(header)
			if err := dec.Decode(h); err != nil {
				return nil, nil, fmt.Errorf("%s:%d: %w", path, n, err)
			}
			continue
		}
		r := new(record)
		if err := dec.Decode(r); err != nil {
			return nil, nil, fmt.Errorf("%s:%d: %w", path, n, err)
		}
		if recs[r.key()] != nil {
			return nil, nil, fmt.Errorf("%s:%d: %s recorded twice", path, n, r.key())
		}
		recs[r.key()] = r
	}
	if err := sc.Err(); err != nil {
		return nil, nil, err
	}
	if h == nil {
		return nil, nil, fmt.Errorf("%s: empty", path)
	}
	return h, recs, nil
}
