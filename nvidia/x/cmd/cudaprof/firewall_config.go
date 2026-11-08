package main

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
)

// parseAPIFirewallSpec parses a --api-firewall CLI flag value into a
// DriverAPIFirewall or unfiltered setting.
//
// Supported forms:
//   - "default": returns DefaultDriverAPIFirewall()
//   - "off", "none", "unfiltered": disables driver API firewall filtering
//   - JSON object or array of FirewallRule
//   - semicolon-separated rules "op:token1,token2;op:token3" where each token
//     is a category, module, or function name/glob.
func parseAPIFirewallSpec(spec string) (*cuptiactivity.DriverAPIFirewall, bool, error) {
	s := strings.TrimSpace(spec)
	switch strings.ToLower(s) {
	case "", "default":
		return cuptiactivity.DefaultDriverAPIFirewall(), false, nil
	case "off", "none", "unfiltered":
		return nil, true, nil
	}

	if strings.HasPrefix(s, "{") {
		var fw cuptiactivity.DriverAPIFirewall
		dec := json.NewDecoder(strings.NewReader(s))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&fw); err != nil {
			return nil, false, fmt.Errorf("parse --api-firewall JSON: %w", err)
		}
		if err := fw.Validate(); err != nil {
			return nil, false, err
		}
		return &fw, false, nil
	}
	if strings.HasPrefix(s, "[") {
		var rules []cuptiactivity.FirewallRule
		dec := json.NewDecoder(strings.NewReader(s))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&rules); err != nil {
			return nil, false, fmt.Errorf("parse --api-firewall JSON rules: %w", err)
		}
		fw := &cuptiactivity.DriverAPIFirewall{Rules: rules}
		if err := fw.Validate(); err != nil {
			return nil, false, err
		}
		return fw, false, nil
	}

	var rules []cuptiactivity.FirewallRule
	for _, clause := range strings.Split(s, ";") {
		clause = strings.TrimSpace(clause)
		if clause == "" {
			continue
		}
		opStr, rest, hasColon := strings.Cut(clause, ":")
		rule := cuptiactivity.FirewallRule{
			Op: cuptiactivity.FirewallOp(strings.TrimSpace(opStr)),
		}
		if hasColon {
			for _, tok := range strings.Split(rest, ",") {
				tok = strings.TrimSpace(tok)
				if tok == "" {
					continue
				}
				if strings.EqualFold(tok, "all") || tok == "*" {
					continue
				}
				if isKnownFirewallCategory(tok) {
					rule.Categories = append(rule.Categories, cuptiactivity.DriverAPICategory(tok))
				} else if isKnownFirewallModule(tok) {
					rule.Modules = append(rule.Modules, cuptiactivity.DriverAPIModule(tok))
				} else {
					rule.Names = append(rule.Names, tok)
				}
			}
		}
		rules = append(rules, rule)
	}
	if len(rules) == 0 {
		return nil, false, fmt.Errorf("empty --api-firewall specification %q", spec)
	}
	fw := &cuptiactivity.DriverAPIFirewall{Rules: rules}
	if err := fw.Validate(); err != nil {
		return nil, false, err
	}
	return fw, false, nil
}

func isKnownFirewallCategory(tok string) bool {
	probe := &cuptiactivity.DriverAPIFirewall{
		Rules: []cuptiactivity.FirewallRule{
			{Op: cuptiactivity.FirewallInclude, Categories: []cuptiactivity.DriverAPICategory{cuptiactivity.DriverAPICategory(tok)}},
		},
	}
	return probe.Validate() == nil
}

func isKnownFirewallModule(tok string) bool {
	probe := &cuptiactivity.DriverAPIFirewall{
		Rules: []cuptiactivity.FirewallRule{
			{Op: cuptiactivity.FirewallInclude, Modules: []cuptiactivity.DriverAPIModule{cuptiactivity.DriverAPIModule(tok)}},
		},
	}
	return probe.Validate() == nil
}

// filterCaptureDriverAPIs applies fw to the driver API records in result.
// When resolve is nil, cupti.GetCallbackName is used when available, with a
// correlation fallback to result.Activities when CUPTI is not loaded in-process.
func filterCaptureDriverAPIs(result captureResult, fw *cuptiactivity.DriverAPIFirewall, resolve func(uint32) (string, error)) (captureResult, error) {
	if fw == nil {
		return result, nil
	}
	if err := fw.Validate(); err != nil {
		return result, err
	}
	if resolve == nil {
		resolve = func(cbid uint32) (string, error) {
			return cupti.GetCallbackName(cupti.CbDomainDriverApi, cbid)
		}
	}
	correlatedSubtype := make(map[uint32]string, len(result.Activities))
	for _, a := range result.Activities {
		if a.Correlation != 0 {
			correlatedSubtype[a.Correlation] = a.Subtype
		}
	}

	var stats cuptiactivity.FirewallStats
	kept := make([]captureAPI, 0, len(result.APIRecords))
	cbidNames := make(map[uint32]string)
	for _, api := range result.APIRecords {
		if api.Domain != "driver" {
			kept = append(kept, api)
			continue
		}
		stats.TotalDriverAPIs++
		name, ok := cbidNames[api.CallbackID]
		if !ok {
			if resolved, err := resolve(api.CallbackID); err == nil && resolved != "" {
				name = resolved
			} else if subtype := correlatedSubtype[api.Correlation]; subtype != "" {
				switch subtype {
				case "kernel":
					name = "cuLaunchKernel"
				case "memcpy":
					name = "cuMemcpyHtoD_v2"
				case "memset":
					name = "cuMemsetD32_v2"
				}
			}
			cbidNames[api.CallbackID] = name
		}
		if name != "" && !fw.Allow(name) {
			stats.DroppedDriverAPIs++
			continue
		}
		if name == "" && !fw.Allow("cuLaunchKernel") && !fw.Allow("cuCtxGetCurrent") {
			stats.DroppedDriverAPIs++
			continue
		}
		stats.KeptDriverAPIs++
		kept = append(kept, api)
	}
	result.APIRecords = kept
	result.TotalDriverAPIs = stats.TotalDriverAPIs
	result.KeptDriverAPIs = stats.KeptDriverAPIs
	result.DroppedDriverAPIs = stats.DroppedDriverAPIs

	var deviceWork uint64
	for _, a := range result.Activities {
		if a.Subtype == "kernel" || a.Subtype == "memcpy" || a.Subtype == "memset" {
			deviceWork++
		}
	}
	if len(fw.Rules) > 0 {
		if err := stats.CheckBlind(deviceWork); err != nil {
			return result, err
		}
	}
	return result, nil
}
