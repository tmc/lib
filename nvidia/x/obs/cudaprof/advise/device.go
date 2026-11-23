package advise

import (
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const deviceOverrideProvenance = "explicit -device override"

// resolveDeviceOverride resolves an explicit caller-supplied -device override
// to a single product profile. A bare architecture shared by multiple products
// (such as sm_103a) is refused rather than silently guessed.
func resolveDeviceOverride(name string) (devicetable.Profile, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return devicetable.Profile{}, nil
	}
	if p, err := devicetable.LookupDeviceName(name); err == nil {
		return p, nil
	}
	p, err := devicetable.LookupProfile(name)
	if err != nil {
		return devicetable.Profile{}, fmt.Errorf("unknown -device %q: %w", name, err)
	}
	if p.Product == "" {
		note := p.MemoryGBps.Note
		if note == "" {
			note = p.SMs.Note
		}
		if note != "" {
			return devicetable.Profile{}, fmt.Errorf("ambiguous -device %q: %s", name, note)
		}
		return devicetable.Profile{}, fmt.Errorf("ambiguous -device %q: names an architecture shared by multiple products; specify a product name", name)
	}
	return p, nil
}

type smCount struct {
	n int

	// source is empty when the capture recorded the count, and otherwise
	// names the profile it was read from, such as "the B200 datasheet".
	source string

	// datasheet reports that n is not from a device here: an
	// [cudadevicetable.Unverified] or [cudadevicetable.Reported] figure,
	// which findings built on it state and are weighed as suspected.
	datasheet bool
}

// determineSMCount returns the device SM count recorded in the capture or
// implied by the device it names. It returns ok=false when neither says.
//
// An architecture alone does not imply an SM count. sm_90 is a 132-SM H100
// SXM and a 114-SM H100 PCIe, and sm_103 is whatever GB300 or B300 enables;
// the count belongs to a product, and a capture that names only the
// instruction set has not said which product ran it. The one exception is an
// architecture with a single known product whose count was probed.
func determineSMCount(cap *obsprofcore.Capture) (int, bool) {
	c, ok := captureSMCount(cap)
	return c.n, ok
}

func determineSMCountWithPTX(cap *obsprofcore.Capture, ptx parsedPTX) (int, bool) {
	c, ok := captureSMCountWithPTX(cap, ptx)
	return c.n, ok
}

func captureSMCount(cap *obsprofcore.Capture) (smCount, bool) {
	return captureSMCountWithPTX(cap, readPTX(cap))
}

func captureSMCountWithPTX(cap *obsprofcore.Capture, ptx parsedPTX) (smCount, bool) {
	if cap == nil {
		return smCount{}, false
	}
	if ptx.deviceOverride != nil {
		return profileSMCountOverride(*ptx.deviceOverride)
	}
	if n := parseSMCountFromCapture(cap); n > 0 {
		return smCount{n: n}, true
	}
	if p, ok := productProfile(captureDeviceName(cap)); ok {
		return profileSMCount(p)
	}
	arch := archFromParsedPTX(cap, ptx)
	if p, ok := productProfile(arch); ok {
		return profileSMCount(p)
	}
	if p, ok := soleProbedProfile(arch); ok {
		return profileSMCount(p)
	}
	return smCount{}, false
}

func profileSMCountOverride(p devicetable.Profile) (smCount, bool) {
	c, ok := profileSMCount(p)
	if !ok {
		return smCount{}, false
	}
	c.source = fmt.Sprintf("%s (%s)", deviceOverrideProvenance, c.source)
	c.datasheet = true
	return c, true
}

func profileSMCount(p devicetable.Profile) (smCount, bool) {
	if p.SMs.Value <= 0 {
		return smCount{}, false
	}
	switch p.SMs.Source {
	case devicetable.Probed:
		return smCount{n: int(p.SMs.Value), source: "the probed " + p.Product}, true
	case devicetable.Reported:
		return smCount{n: int(p.SMs.Value), source: "the " + p.Product + "'s reported count (" + p.SMs.Note + ")", datasheet: true}, true
	}
	return smCount{n: int(p.SMs.Value), source: "the " + p.Product + " datasheet", datasheet: true}, true
}

// describe returns the count with its source, for a finding's text.
func (c smCount) describe() string {
	if c.source == "" {
		return fmt.Sprintf("%d SMs", c.n)
	}
	return fmt.Sprintf("%d SMs per %s, not recorded in this capture", c.n, c.source)
}

// productProfile returns the datasheet profile of the one product name
// names, such as "NVIDIA GB300", "NVIDIA H100 PCIe" or the H100 SXM's
// "NVIDIA H100 80GB HBM3" (see [cudadevicetable.LookupDeviceName]). A name
// that names no one product, such as "NVIDIA H100", whose SXM and PCIe
// parts enable different SM counts, has none.
func productProfile(name string) (devicetable.Profile, bool) {
	p, err := devicetable.LookupDeviceName(name)
	return p, err == nil
}

// soleProbedProfile returns the profile of arch's only listed product, when
// that product's SM count was probed.
func soleProbedProfile(arch string) (devicetable.Profile, bool) {
	base := devicetable.Normalize(arch)
	if base == "" {
		return devicetable.Profile{}, false
	}
	var found []devicetable.Profile
	for _, n := range devicetable.ProfileNames() {
		p, err := devicetable.LookupProfile(n)
		if err != nil || !strings.EqualFold(p.Product, n) || devicetable.Normalize(p.Target) != base {
			continue
		}
		found = append(found, p)
	}
	if len(found) != 1 || found[0].SMs.Source != devicetable.Probed {
		return devicetable.Profile{}, false
	}
	return found[0], true
}

// captureDeviceName returns the device name the capture records, or "".
// It consults the capture's own device records in priority order:
// SystemInfo.GPUName, capture metadata and provenance files, embedded journal
// device/capability records, and profile comments.
func captureDeviceName(cap *obsprofcore.Capture) string {
	if cap == nil {
		return ""
	}
	if cap.SystemInfo != nil && strings.TrimSpace(cap.SystemInfo.GPUName) != "" {
		return strings.TrimSpace(cap.SystemInfo.GPUName)
	}
	sources := [][]byte{cap.Metadata}
	for _, name := range captureProvenanceFiles {
		sources = append(sources, cap.Files[name])
	}
	for _, data := range sources {
		if s := deviceNameFromJSON(data); s != "" {
			return s
		}
	}
	if s := deviceNameFromJournals(cap); s != "" {
		return s
	}
	if cap.Profile != nil {
		for _, c := range cap.Profile.Comments {
			if cand := deviceNameFromComment(c); cand != "" {
				return cand
			}
		}
	}
	return ""
}

func deviceNameFromJSON(data []byte) string {
	if len(data) == 0 {
		return ""
	}
	var m map[string]any
	if json.Unmarshal(data, &m) != nil {
		return ""
	}
	if s := findDeviceStringInMap(m); s != "" {
		return s
	}
	if host := findStringInMap(m, "host_node", "host", "hostname"); host != "" {
		if prod := productFromHostNode(host); prod != "" {
			return prod
		}
	}
	return ""
}

func findDeviceStringInMap(m map[string]any) string {
	if s := directStringInMap(m, "device", "device_name", "deviceName", "gpu", "product", "gpu_name", "gpuName"); s != "" {
		return s
	}
	for _, infoKey := range []string{"device_info", "deviceInfo", "gpu_info", "gpuInfo"} {
		if sub, ok := m[infoKey].(map[string]any); ok {
			if s := directStringInMap(sub, "device", "device_name", "deviceName", "gpu", "product", "gpu_name", "gpuName", "name"); s != "" {
				return s
			}
		}
	}
	for _, listKey := range []string{"devices", "gpus"} {
		if list, ok := m[listKey].([]any); ok {
			for _, item := range list {
				if sub, ok := item.(map[string]any); ok {
					if s := directStringInMap(sub, "device", "device_name", "deviceName", "gpu", "product", "gpu_name", "gpuName", "name"); s != "" {
						return s
					}
				}
			}
		}
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		if sub, ok := m[k].(map[string]any); ok {
			if s := findDeviceStringInMap(sub); s != "" {
				return s
			}
		}
	}
	return ""
}

// deviceNameFromJournals inspects early metadata frames (bootstrap, capability,
// or device_info) of embedded capture journals for recorded device names.
func deviceNameFromJournals(cap *obsprofcore.Capture) string {
	if cap == nil || len(cap.Files) == 0 {
		return ""
	}
	for _, name := range cap.JournalNames() {
		raw := cap.Files[name]
		if len(raw) == 0 {
			continue
		}
		rc, err := timeline.OpenJournal(raw, obsprofcore.MaxCaptureInputBytes)
		if err != nil {
			continue
		}
		dec := wire.NewDecoder(rc, wire.Limits{MaxRecords: 8})
		var found string
		for i := 0; i < 8; i++ {
			rec, err := dec.Next()
			if err != nil {
				if err == io.EOF {
					break
				}
				break
			}
			if rec.Kind != wire.KindBootstrap && rec.Kind != wire.KindCapability {
				continue
			}
			if s := deviceNameFromJSON(rec.Payload); s != "" {
				found = s
				break
			}
		}
		_ = rc.Close()
		if found != "" {
			return found
		}
	}
	return ""
}

func deviceNameFromComment(c string) string {
	trimmed := strings.TrimSpace(c)
	if trimmed == "" || strings.HasPrefix(trimmed, "#cudaprof:capture:") {
		return ""
	}
	if _, ok := productProfile(trimmed); ok {
		return trimmed
	}
	for _, prefix := range []string{"device:", "gpu:", "gpu_name:", "product:"} {
		if len(trimmed) > len(prefix) && strings.EqualFold(trimmed[:len(prefix)], prefix) {
			rest := strings.TrimSpace(trimmed[len(prefix):])
			if _, ok := productProfile(rest); ok {
				return rest
			}
		}
	}
	return ""
}

func productFromHostNode(host string) string {
	if p, ok := productProfile(host); ok {
		return "NVIDIA " + p.Product
	}
	s := strings.ToLower(host)
	for _, pair := range []struct {
		token   string
		product string
	}{
		{"gb300", "NVIDIA GB300"},
		{"gb200", "NVIDIA GB200"},
		{"b300", "NVIDIA B300"},
		{"b200", "NVIDIA B200"},
		{"h200", "NVIDIA H200"},
		{"h100", "NVIDIA H100"},
		{"a100", "NVIDIA A100"},
		{"l40s", "NVIDIA L40S"},
		{"2xl4", "NVIDIA L4"},
		{"4xl4", "NVIDIA L4"},
		{"8xl4", "NVIDIA L4"},
		{"-l4-", "NVIDIA L4"},
		{"gb10", "NVIDIA GB10"},
	} {
		if strings.Contains(s, pair.token) {
			return pair.product
		}
	}
	return ""
}

// captureProvenanceFiles are the capture files that may record device facts.
var captureProvenanceFiles = []string{"capture-provenance.json", "capture-status.json", "status.json", "manifest.json", "provenance.json"}

// directStringInMap returns the first non-empty string directly under one of
// keys in m without recursing into nested maps.
func directStringInMap(m map[string]any, keys ...string) string {
	for _, k := range keys {
		if s, ok := m[k].(string); ok && strings.TrimSpace(s) != "" {
			return strings.TrimSpace(s)
		}
	}
	return ""
}

// findStringInMap returns the first non-empty string under one of keys in m
// or, failing that, in a map nested in m (iterated in deterministic key order).
func findStringInMap(m map[string]any, keys ...string) string {
	if s := directStringInMap(m, keys...); s != "" {
		return s
	}
	subKeys := make([]string, 0, len(m))
	for k := range m {
		subKeys = append(subKeys, k)
	}
	sort.Strings(subKeys)
	for _, k := range subKeys {
		if sub, ok := m[k].(map[string]any); ok {
			if s := findStringInMap(sub, keys...); s != "" {
				return s
			}
		}
	}
	return ""
}

func findSMCountInMap(m map[string]any) int {
	for _, k := range []string{"sm_count", "smCount", "multiprocessor_count", "multiprocessorCount", "sms", "sm_num"} {
		switch v := m[k].(type) {
		case float64:
			if v > 0 {
				return int(v)
			}
		case string:
			if n, err := strconv.Atoi(v); err == nil && n > 0 {
				return n
			}
		}
	}
	for _, v := range m {
		if sub, ok := v.(map[string]any); ok {
			if n := findSMCountInMap(sub); n > 0 {
				return n
			}
		}
	}
	return 0
}
