package cudaprof

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// NativeCounterSet identifies a completed native counter image and its
// launch callback. An activity journal must establish execution identity.
type NativeCounterSet struct {
	Index                    int
	Image                    uint32
	Symbol                   string
	ContextID, CorrelationID uint32
}

// NativeCounterReport retains launch identities from a finalized agent
// metrics object. Consumers must check ownership against a finalized journal.
type NativeCounterReport struct {
	PID, Generation uint64
	Chip            string
	CUPTI           uint32
	Sets            []NativeCounterSet
	InputsSHA256    *NativeCounterInputs // Nil when the collector did not attest the input bytes.
}

// NativeCounterInputs identifies the exact request and plan bytes read by
// the collector. Text files are hashed before the collector parses them.
type NativeCounterInputs struct {
	Request     string `json:"request"`
	ChipRequest string `json:"chip_request"`
	Names       string `json:"names"`
	Config      string `json:"config"`
}

type agentMetrics struct {
	Version    int    `json:"version"`
	Passes     uint32 `json:"passes"`
	CUPTI      uint32 `json:"cupti_version"`
	PID        uint64 `json:"pid"`
	Generation uint64 `json:"generation"`
	Reason     string `json:"reason"`
	Chip       string `json:"chip"`
	Starts     uint64 `json:"starts"`
	Poisoned   string `json:"profiler_poisoned"`
	Kernels    []struct {
		Index uint32 `json:"index"`
		Name  string `json:"name"`
	} `json:"kernels"`
	Sets []struct {
		Image  uint32 `json:"image"`
		Kernel uint32 `json:"kernel"`
		Ranges uint64 `json:"ranges"`
	} `json:"sets"`
	Sampled   []uint64        `json:"sampled_correlation_ids"`
	Truncated bool            `json:"sampled_ids_truncated"`
	Inputs    json.RawMessage `json:"inputs_sha256"`
}

type agentSetEvidence struct {
	Passes uint32 `json:"passes"`
	Launch *struct {
		ContextID     uint32 `json:"context_id"`
		CorrelationID uint32 `json:"correlation_id"`
	} `json:"launch"`
}

// metricEvidenceKeys checks that the identity fields of an object are
// explicit, canonical, and unique. The legacy report decoder separately
// retains counters for display when identity cannot be established.
func metricEvidenceKeys(data []byte, required []string, optional ...string) map[string]json.RawMessage {
	d := json.NewDecoder(bytes.NewReader(data))
	if tok, err := d.Token(); err != nil || tok != json.Delim('{') {
		return nil
	}
	fields := make(map[string]json.RawMessage)
	for d.More() {
		tok, err := d.Token()
		key, ok := tok.(string)
		if err != nil || !ok {
			return nil
		}
		var value json.RawMessage
		if err := d.Decode(&value); err != nil {
			return nil
		}
		for _, keys := range [][]string{required, optional} {
			for _, name := range keys {
				if !strings.EqualFold(key, name) {
					continue
				}
				if key != name || fields[name] != nil || bytes.Equal(value, []byte("null")) {
					return nil
				}
				fields[name] = value
			}
		}
	}
	if _, err := d.Token(); err != nil {
		return nil
	}
	for _, name := range required {
		if fields[name] == nil {
			return nil
		}
	}
	return fields
}

// agentSetEvidenceFor verifies selectors before interpreting the optional
// launch details. An ambiguous selector can misidentify a sibling set, so
// the report cannot provide identity evidence when any selector is malformed.
func agentSetEvidenceFor(data []byte, a agentMetrics) []agentSetEvidence {
	run := metricEvidenceKeys(data, []string{
		"version", "passes", "pid", "generation", "chip", "cupti_version", "reason",
		"profiler_poisoned", "starts", "sampled_ids_truncated", "sampled_correlation_ids", "kernels", "sets",
	}, "inputs_sha256")
	if run == nil {
		return nil
	}
	var kernels, sets []json.RawMessage
	if err := json.Unmarshal(run["kernels"], &kernels); err != nil || len(kernels) != len(a.Kernels) {
		return nil
	}
	if err := json.Unmarshal(run["sets"], &sets); err != nil || len(sets) != len(a.Sets) {
		return nil
	}
	index := make(map[uint32]bool, len(kernels))
	for i, raw := range kernels {
		k := a.Kernels[i]
		if metricEvidenceKeys(raw, []string{"index", "name"}) == nil || k.Name == "" || index[k.Index] {
			return nil
		}
		index[k.Index] = true
	}
	evidence := make([]agentSetEvidence, len(sets))
	for i, raw := range sets {
		fields := metricEvidenceKeys(raw, []string{"image", "kernel", "ranges"}, "passes", "launch")
		if fields == nil || !index[a.Sets[i].Kernel] {
			return nil
		}
		if launch := fields["launch"]; launch != nil {
			if fields["passes"] == nil || metricEvidenceKeys(launch, []string{"context_id", "correlation_id"}) == nil {
				return nil
			}
			if err := json.Unmarshal(raw, &evidence[i]); err != nil {
				return nil
			}
		}
	}
	return evidence
}

// ParseNativeCounterReport extracts exact, unambiguous single-pass set
// identities from a native metrics-PID-GENERATION.json object. The report
// context is independent of the verified image payload.
func ParseNativeCounterReport(data []byte) (NativeCounterReport, error) {
	var a agentMetrics
	if err := json.Unmarshal(data, &a); err != nil {
		return NativeCounterReport{}, err
	}
	if a.Version != 1 || a.Passes != 1 || a.PID == 0 || a.Generation == 0 ||
		a.Chip == "" || a.CUPTI == 0 || a.Reason != "" || a.Poisoned != "" ||
		a.Truncated || a.Starts != uint64(len(a.Sampled)) {
		return NativeCounterReport{}, errors.New("native counter report lacks complete single-pass provenance")
	}
	evidence := agentSetEvidenceFor(data, a)
	if evidence == nil {
		return NativeCounterReport{}, errors.New("ambiguous or incomplete native counter report fields")
	}
	images := make(map[uint32]int)
	claims := make(map[uint32]int)
	samples := make(map[uint64]int)
	kernels := make(map[uint32]string)
	for _, id := range a.Sampled {
		samples[id]++
	}
	for _, k := range a.Kernels {
		kernels[k.Index] = k.Name
	}
	for i, e := range evidence {
		images[a.Sets[i].Image]++
		if e.Launch != nil {
			claims[e.Launch.CorrelationID]++
		}
	}
	report := NativeCounterReport{PID: a.PID, Generation: a.Generation, Chip: a.Chip, CUPTI: a.CUPTI}
	if len(a.Inputs) != 0 {
		if metricEvidenceKeys(a.Inputs, []string{"request", "chip_request", "names", "config"}) == nil {
			return NativeCounterReport{}, errors.New("ambiguous or incomplete native counter input digests")
		}
		var inputs NativeCounterInputs
		if err := json.Unmarshal(a.Inputs, &inputs); err != nil {
			return NativeCounterReport{}, err
		}
		for _, digest := range []string{inputs.Request, inputs.ChipRequest, inputs.Names, inputs.Config} {
			b, err := hex.DecodeString(digest)
			if err != nil || len(b) != 32 || digest != strings.ToLower(digest) || digest == strings.Repeat("0", 64) {
				return NativeCounterReport{}, errors.New("invalid native counter input digest")
			}
		}
		report.InputsSHA256 = &inputs
	}
	for i, e := range evidence {
		s := a.Sets[i]
		if launch := e.Launch; e.Passes == 1 && s.Ranges == 1 && images[s.Image] == 1 &&
			launch != nil && launch.ContextID != 0 && launch.CorrelationID != 0 &&
			samples[uint64(launch.CorrelationID)] == 1 && claims[launch.CorrelationID] == 1 {
			report.Sets = append(report.Sets, NativeCounterSet{
				Index: i, Image: s.Image, Symbol: kernels[s.Kernel],
				ContextID: launch.ContextID, CorrelationID: launch.CorrelationID,
			})
		}
	}
	return report, nil
}

// nativeCounterImageMagic starts a counter image file, before the header's
// version (1), the CUPTI version, the chip name in 32 bytes and the image
// length; integers are little-endian. The agent writes it
// (metrics_image_header in cupti_metrics.h).
const nativeCounterImageMagic = "CUDAPCDI"

// ParseNativeCounterImage splits a counter image file into what produced the
// image and the image. It checks the file only against itself.
func ParseNativeCounterImage(data []byte) (chip string, cupti uint32, image []byte, err error) {
	const header = 8 + 4 + 4 + 32 + 8
	if len(data) < header || string(data[:8]) != nativeCounterImageMagic {
		return "", 0, nil, errors.New("not a counter image file: it does not start with the header that says what produced it")
	}
	if v := binary.LittleEndian.Uint32(data[8:]); v != 1 {
		return "", 0, nil, fmt.Errorf("counter image header version %d, want 1", v)
	}
	cupti = binary.LittleEndian.Uint32(data[12:])
	name := data[16:48]
	if i := bytes.IndexByte(name, 0); i >= 0 {
		name = name[:i]
	}
	chip = string(name)
	image = data[header:]
	if n := binary.LittleEndian.Uint64(data[48:]); n == 0 || n != uint64(len(image)) {
		return "", 0, nil, fmt.Errorf("counter image file holds %d image bytes, its header says %d", len(image), n)
	}
	if chip == "" || cupti == 0 {
		return "", 0, nil, errors.New("counter image header names no chip or no CUPTI version")
	}
	return chip, cupti, image, nil
}
