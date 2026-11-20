package budget

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"fmt"
)

//go:generate go test -count=1 -run ^TestKernelInventoryFacts$ -write-kernel-facts

//go:embed testdata/inventory.json
var inventoryJSON []byte

//go:embed testdata/census.jsonl
var censusJSON []byte

// KernelFact links an inventoried entry and launcher to recorded compiler facts.
// Each row describes one target. A nil ExternShared or DynamicSharedMem means
// the census records no value; it does not mean false or zero. PTXAS describes
// the whole translation unit. No cubin or SASS listing is included.
type KernelFact struct {
	Unit              string   `json:"unit"`
	Entry             string   `json:"entry"`
	Arch              string   `json:"arch"`
	Launcher          string   `json:"launcher"`
	Block             int      `json:"block"`
	SharedMem         int      `json:"shared_mem"`
	DeclaredSharedMem int      `json:"declared_shared_mem"`
	ExternShared      *bool    `json:"-"`
	DynamicSharedMem  *int     `json:"-"`
	PTXAS             []string `json:"-"`
	SourceSHA256      string   `json:"-"`
	SASSSHA256        string   `json:"-"`
	CompileError      string   `json:"-"`
}

// KernelFacts returns the generated inventory joined to the recorded census.
// It reads embedded data and requires neither a toolkit nor a device. The
// returned slices and pointers belong to the caller.
func KernelFacts() ([]KernelFact, error) {
	var facts []KernelFact
	dec := json.NewDecoder(bytes.NewReader(inventoryJSON))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&facts); err != nil {
		return nil, fmt.Errorf("read kernel inventory: %w", err)
	}
	_, records, err := readCensusData("embedded census", censusJSON)
	if err != nil {
		return nil, err
	}
	for i := range facts {
		f := &facts[i]
		r := records[f.Unit+"@"+f.Arch]
		if r == nil {
			continue
		}
		f.PTXAS = append([]string(nil), r.PTXAS...)
		f.SourceSHA256, f.SASSSHA256, f.CompileError = r.Source, r.SASS, r.Error
		for entry, value := range r.Extern {
			if entryKey(entry) == entryKey(f.Entry) {
				f.ExternShared = new(bool)
				*f.ExternShared = value
			}
		}
		for entry, value := range r.Smem {
			if entryKey(entry) == entryKey(f.Entry) {
				f.DynamicSharedMem = new(int)
				*f.DynamicSharedMem = value
			}
		}
	}
	return facts, nil
}
