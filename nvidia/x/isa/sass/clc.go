package sass

// ClusterCancelCount counts static cluster launch control cancel instructions.
// A count describes the function's code, independent of what executed.
func (f *Function) ClusterCancelCount() int {
	if f == nil {
		return 0
	}
	count := 0
	for _, inst := range f.Instructions {
		if BaseOpcode(inst.Opcode) == "UGETNEXTWORKID" {
			count++
		}
	}
	return count
}
