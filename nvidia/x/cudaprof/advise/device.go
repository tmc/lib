package advise

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

// An smCount is the SM count of the device a capture ran on and where it
// came from. The source matters: an SM count the device reported is a fact
// about that run, while a datasheet figure is a fact about a product the run
// may or may not have been, and the arithmetic built on either reads the
// same.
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
func determineSMCount(cap *cudacapture.Capture) (int, bool) {
	c, ok := captureSMCount(cap)
	return c.n, ok
}

func determineSMCountWithPTX(cap *cudacapture.Capture, ptx parsedPTX) (int, bool) {
	c, ok := captureSMCountWithPTX(cap, ptx)
	return c.n, ok
}

func captureSMCount(cap *cudacapture.Capture) (smCount, bool) {
	return captureSMCountWithPTX(cap, readPTX(cap))
}

func captureSMCountWithPTX(cap *cudacapture.Capture, ptx parsedPTX) (smCount, bool) {
	if cap == nil {
		return smCount{}, false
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

func profileSMCount(p cudadevicetable.Profile) (smCount, bool) {
	if p.SMs.Value <= 0 {
		return smCount{}, false
	}
	switch p.SMs.Source {
	case cudadevicetable.Probed:
		return smCount{n: int(p.SMs.Value), source: "the probed " + p.Product}, true
	case cudadevicetable.Reported:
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
func productProfile(name string) (cudadevicetable.Profile, bool) {
	p, err := cudadevicetable.LookupDeviceName(name)
	return p, err == nil
}

// soleProbedProfile returns the profile of arch's only listed product, when
// that product's SM count was probed.
func soleProbedProfile(arch string) (cudadevicetable.Profile, bool) {
	base := cudadevicetable.Normalize(arch)
	if base == "" {
		return cudadevicetable.Profile{}, false
	}
	var found []cudadevicetable.Profile
	for _, n := range cudadevicetable.ProfileNames() {
		p, err := cudadevicetable.LookupProfile(n)
		if err != nil || !strings.EqualFold(p.Product, n) || cudadevicetable.Normalize(p.Target) != base {
			continue
		}
		found = append(found, p)
	}
	if len(found) != 1 || found[0].SMs.Source != cudadevicetable.Probed {
		return cudadevicetable.Profile{}, false
	}
	return found[0], true
}

// captureDeviceName returns the device name the capture records, or "".
func captureDeviceName(cap *cudacapture.Capture) string {
	if cap == nil {
		return ""
	}
	if cap.SystemInfo != nil && cap.SystemInfo.GPUName != "" {
		return cap.SystemInfo.GPUName
	}
	sources := [][]byte{cap.Metadata}
	for _, name := range captureProvenanceFiles {
		sources = append(sources, cap.Files[name])
	}
	for _, data := range sources {
		var m map[string]any
		if len(data) == 0 || json.Unmarshal(data, &m) != nil {
			continue
		}
		if s := findStringInMap(m, "device", "device_name", "deviceName", "gpu", "product", "gpu_name", "gpuName"); s != "" {
			return s
		}
		if host := findStringInMap(m, "host_node", "host", "hostname"); host != "" {
			if prod := productFromHostNode(host); prod != "" {
				return prod
			}
		}
	}
	if cap.Profile != nil {
		for _, c := range cap.Profile.Comments {
			if _, ok := productProfile(c); ok {
				return c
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

// findStringInMap returns the first non-empty string under one of keys in m
// or, failing that, in a map nested in m.
func findStringInMap(m map[string]any, keys ...string) string {
	for _, k := range keys {
		if s, ok := m[k].(string); ok && s != "" {
			return s
		}
	}
	for _, v := range m {
		if sub, ok := v.(map[string]any); ok {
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
