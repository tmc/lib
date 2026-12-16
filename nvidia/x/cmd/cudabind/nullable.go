package main

import (
	"fmt"
	"strings"
)

// A template base selects every bound specialization. Each one must
// declare the named pointer. Go spellings never change the C contract.
func validateNullable(cfg *config, m *module) error {
	for _, spec := range cfg.nullable {
		i := strings.LastIndexByte(spec, '.')
		if i <= 0 || i == len(spec)-1 {
			return fmt.Errorf("-nullable %q: want kernel.param", spec)
		}
		name, arg := spec[:i], spec[i+1:]
		found := false
		for _, k := range m.kernels {
			if name != k.name && name != k.templateBase {
				continue
			}
			found = true
			var pointer bool
			for _, p := range k.params {
				if p.cName == arg {
					pointer = p.slice
					break
				}
			}
			if !pointer {
				return fmt.Errorf("-nullable %q: kernel %s has no pointer parameter %s", spec, k.name, arg)
			}
		}
		if !found {
			return fmt.Errorf("-nullable %q: unknown kernel %s", spec, name)
		}
	}
	return nil
}

func nullable(cfg *config, k *kernel, p param) bool {
	for _, spec := range cfg.nullable {
		if spec == k.name+"."+p.cName || k.templateBase != "" && spec == k.templateBase+"."+p.cName {
			return true
		}
	}
	return false
}
