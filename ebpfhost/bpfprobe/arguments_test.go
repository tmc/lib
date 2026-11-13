package bpfprobe

import (
	"testing"
)

func TestProgramRequestedArguments(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			var args [11]uint64
			for i := range args {
				args[i] = uint64(100 + i)
			}
			for _, noArgs := range []bool{false, true} {
				v := newProbeVM(t)
				v.registers(abi, args, 0)
				for address := uint64(0x3000); address < 0x3100; address++ {
					delete(v.mem, address)
				}
				config := Config{ArgumentsMask: 1}
				if noArgs {
					config = Config{NoArguments: true}
				}
				event := v.run(testProgram(config, abi))
				if v.userReads != 0 {
					t.Fatal("unrequested stack arguments were read", v.userReadRanges)
				}
				if noArgs {
					if v.registerReads != 0 || event.ArgumentsMask != 0 || event.Arguments != ([11]uint64{}) || event.ReturnValue != 0 || event.StackPointer != 0 || event.InstructionPointer != 0 {
						t.Fatalf("no-argument entry read pt_regs %+v", event)
					}
				} else {
					if event.ArgumentsMask != 1 || event.Arguments[0] != 100 {
						t.Fatalf("requested argument missing %+v", event)
					}
					for i := 1; i < 11; i++ {
						if event.Arguments[i] != 0 {
							t.Fatal("unrequested argument retained", i, event.Arguments[i])
						}
					}
				}
			}
		})
	}
}

func TestProgramSparseStackArguments(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			first, last := len(abi.args), 10
			mask := uint16(1<<first | 1<<last)
			v := newProbeVM(t)
			var args [11]uint64
			args[first] = 123
			args[last] = 456
			v.registers(abi, args, 0)
			for address := uint64(0x3000); address < 0x3100; address++ {
				delete(v.mem, address)
			}
			firstAddress := uint64(0x3000) + uint64(abi.stack)
			lastAddress := firstAddress + uint64(8*(last-first))
			v.put64(firstAddress, 123)
			v.put64(lastAddress, 456)
			event := v.run(testProgram(Config{ArgumentsMask: mask}, abi))
			if event.ArgumentsMask != mask || event.Arguments[first] != 123 || event.Arguments[last] != 456 {
				t.Fatalf("sparse arguments %+v", event)
			}
			if v.userReads != 2 || len(v.userReadRanges) != 2 || v.userReadRanges[0] != ([2]uint64{firstAddress, 8}) || v.userReadRanges[1] != ([2]uint64{lastAddress, 8}) {
				t.Fatal("sparse capture read unrequested bytes", v.userReadRanges)
			}
			for i, value := range event.Arguments {
				if mask&(1<<i) == 0 && value != 0 {
					t.Fatal("unrequested sparse argument retained", i, value)
				}
			}
		})
	}
}

func TestProgramRequestedBadStackUnknown(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			v := newProbeVM(t)
			var args [11]uint64
			args[0] = 123
			v.registers(abi, args, 0)
			for address := uint64(0x3000); address < 0x3100; address++ {
				delete(v.mem, address)
			}
			first := len(abi.args)
			event := v.run(testProgram(Config{ArgumentsMask: 1 | 1<<first}, abi))
			if event.ArgumentsMask != 1 || event.Arguments[0] != 123 || event.Arguments[first] != 0 || v.userReads != 1 {
				t.Fatalf("requested bad stack became known %+v", event)
			}
		})
	}
}

func TestProgramNoArgumentsReturnMetadata(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			v := newProbeVM(t)
			v.registers(abi, [11]uint64{}, 0)
			v.put64(0x2000+uint64(abi.ret), 7)
			event := v.run(testProgram(Config{Return: true, NoArguments: true}, abi))
			if !event.ReturnKnown || event.ReturnValue != 7 || event.ArgumentsMask != 0 || event.StackPointer != 0x3000 || event.InstructionPointer != 0xdead || v.userReads != 0 {
				t.Fatalf("return metadata changed %+v", event)
			}
		})
	}
}

func TestProgramArgumentLegacyCompatibility(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			var records [][]byte
			for _, mask := range []uint16{0, 0x7ff} {
				v := newProbeVM(t)
				var args [11]uint64
				for i := range args {
					args[i] = uint64(i + 1)
				}
				v.registers(abi, args, 0)
				event := v.run(testProgram(Config{ArgumentsMask: mask}, abi))
				if event.ArgumentsMask != 0x7ff || event.Arguments != args {
					t.Fatalf("legacy arguments changed %+v", event)
				}
				records = append(records, append([]byte(nil), v.record...))
			}
			if string(records[0]) != string(records[1]) {
				t.Fatal("legacy zero mask differs from explicit all slots")
			}
		})
	}
}

func TestArgumentCaptureValidation(t *testing.T) {
	group, backend, path := fakeSystem(t, 4)
	defer group.Close()
	for _, config := range []Config{
		{ArgumentsMask: 0x800}, {ArgumentsMask: 1, NoArguments: true},
		{NoArguments: true, OutputPointer: true, CorrelationTag: 1},
		{ArgumentsMask: 1, OutputPointer: true, OutputArgument: 10, CorrelationTag: 1},
		{ArgumentsMask: 1, MemoryRead: &MemoryRead{Argument: 1, Size: 8}},
	} {
		config.Path = path
		config.PID = 1
		if _, err := validateConfig(config); err == nil {
			t.Fatal("accepted invalid argument capture", config)
		}
	}
	pair := []Config{{Path: path, ArgumentsMask: 1, OutputPointer: true, CorrelationTag: 1}, {Path: path, ArgumentsMask: 3, OutputPointer: true, CorrelationTag: 1, Return: true}}
	if err := group.Add("mismatched", pair); err == nil || len(backend.attachments) != 0 {
		t.Fatal("accepted mismatched paired masks", err)
	}
	pair[0].ArgumentsMask = 0
	pair[1].ArgumentsMask = 0x7ff
	if err := group.Add("legacy", pair); err != nil {
		t.Fatal("equivalent legacy pair refused", err)
	}

}

func TestProgramPartialMaskDoesNotReadEntryReturnRegister(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			v := newProbeVM(t)
			var args [11]uint64
			args[0] = 999
			args[1] = 123
			v.registers(abi, args, 0)
			// On arm64 the entry return-register slot is also argument zero.
			event := v.run(testProgram(Config{ArgumentsMask: 2}, abi))
			if event.ArgumentsMask != 2 || event.Arguments[0] != 0 || event.Arguments[1] != 123 || event.ReturnValue != 0 || v.registerReads != 3 {
				t.Fatalf("partial mask read extra entry register %+v reads%d", event, v.registerReads)
			}
		})
	}
}
