package launchplan

import (
	"encoding/hex"
	"fmt"
)

// Mutate plants one named fault in a plan, for calibrating replay. It
// chooses a site where the fault changes behaviour, not a padding byte or a
// pair of steps that commute, and returns a description of it.
//
//	zero-byte     clear the first nonzero literal parameter byte
//	drop-byte     drop the last byte of the first literal field
//	swap-binding  swap the buffers of a launch's first two pointer fields
//	              that name different buffers
//	reorder       swap the first two adjacent launches that share a buffer
//	tensor-bytes  shrink the first input's tensor_bytes by 4
//	no-reason     mark the plan unreplayable with no reason
//	bad-reason    mark the plan unreplayable for a reason SPEC §6.8 lacks
func Mutate(p *Plan, name string) (string, error) {
	switch name {
	case "tensor-bytes":
		for i, b := range p.Buffers {
			if b.Role == RoleInput {
				p.Buffers[i].TensorBytes -= 4
				return fmt.Sprintf("buffer %s: tensor_bytes %d", b.Name, p.Buffers[i].TensorBytes), nil
			}
		}
	case "no-reason":
		p.Replayable, p.Unreplayable = false, nil
		return "replayable false, no reason", nil
	case "bad-reason":
		p.Replayable, p.Unreplayable = false, []string{"cosmic_ray"}
		return "replayable false for cosmic_ray", nil

	case "zero-byte":
		for i, s := range p.Steps {
			if s.Params == nil {
				continue
			}
			for j, f := range s.Params.Fields {
				if f.Kind != KindBytes {
					continue
				}
				b, _ := hex.DecodeString(f.Hex)
				for k := range b {
					if b[k] != 0 {
						old := b[k]
						b[k] = 0
						s.Params.Fields[j].Hex = hex.EncodeToString(b)
						return fmt.Sprintf("step %d (%s): param byte %d %#x -> 0", i, s.Entry, f.Offset+k, old), nil
					}
				}
			}
		}
	case "drop-byte":
		for i, s := range p.Steps {
			if s.Params == nil {
				continue
			}
			for j, f := range s.Params.Fields {
				if f.Kind == KindBytes && len(f.Hex) > 2 {
					s.Params.Fields[j].Hex = f.Hex[:len(f.Hex)-2]
					s.Params.SizeBytes--
					return fmt.Sprintf("step %d (%s): dropped byte %d, size_bytes %d", i, s.Entry, f.Offset+len(f.Hex)/2-1, s.Params.SizeBytes), nil
				}
			}
		}
	case "swap-binding":
		for i, s := range p.Steps {
			if s.Params == nil {
				continue
			}
			first := -1
			for j, f := range s.Params.Fields {
				if f.Kind != KindPtr {
					continue
				}
				if first < 0 {
					first = j
					continue
				}
				a, b := &s.Params.Fields[first], &s.Params.Fields[j]
				if a.Buffer != b.Buffer {
					a.Buffer, b.Buffer = b.Buffer, a.Buffer
					a.BufferOffset, b.BufferOffset = b.BufferOffset, a.BufferOffset
					return fmt.Sprintf("step %d (%s): swapped %s and %s", i, s.Entry, b.Buffer, a.Buffer), nil
				}
			}
		}
	case "reorder":
		for i := 0; i+1 < len(p.Steps); i++ {
			a, b := p.Steps[i], p.Steps[i+1]
			if a.Op == OpLaunch && b.Op == OpLaunch && shareBuffer(a, b) {
				p.Steps[i], p.Steps[i+1] = b, a
				return fmt.Sprintf("swapped steps %d (%s) and %d (%s)", i, a.Entry, i+1, b.Entry), nil
			}
		}
	default:
		return "", fmt.Errorf("unknown mutant %q", name)
	}
	return "", fmt.Errorf("mutant %s: no site in plan %s", name, p.ID)
}

func shareBuffer(a, b Step) bool {
	used := map[string]bool{}
	for _, f := range a.Params.Fields {
		if f.Kind == KindPtr {
			used[f.Buffer] = true
		}
	}
	for _, f := range b.Params.Fields {
		if f.Kind == KindPtr && used[f.Buffer] {
			return true
		}
	}
	return false
}
