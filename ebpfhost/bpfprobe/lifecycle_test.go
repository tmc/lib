package bpfprobe

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func lifecycleConfig(exit bool) Config {
	return Config{Tag: 1001, ProcessGeneration: true, lifecycle: true, lifecycleExit: exit, selectedProcesses: true, selectionFD: 5, processLeaderOffset: 16, signalOffset: 24, signalLiveOffset: 8, generationOffset: 0, execOffset: 8, execSize: 8}
}
func lifecycleVM(t *testing.T) *probeVM {
	v := newProbeVM(t)
	v.allowNoRecord = true
	v.selectedCookies = map[uint64]uint64{0x6000: 123}
	v.put64(0x4010, 0x6000)
	v.put64(0x6000, 900)
	v.put64(0x4018, 0x7000)
	v.put64(0x7008, 0)
	return v
}
func TestLifecycleExecMetadataOnly(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			v := lifecycleVM(t)
			v.put64(0x4008, 9)
			// Deliberately provide no tracepoint context memory or pt_regs data.
			event := v.run(buildProgram(lifecycleConfig(false), 1, 2, -1, -1, -1, abi))
			if event.Tag != 1001 || event.ExecID != 9 || !event.ExecIDKnown || !event.ProcessGenerationKnown || event.ProcessGeneration != 900 || !event.ThreadGenerationKnown {
				t.Fatalf("identity %+v", event)
			}
			if len(v.record) != 184 || event.ArgumentsMask != 0 || event.ReturnKnown || event.ReturnValue != 0 || event.StackPointer != 0 || event.InstructionPointer != 0 || event.Arguments != ([11]uint64{}) || v.userReads != 0 || v.registerReads != 0 {
				t.Fatalf("lifecycle observed nonidentity data %+v", event)
			}
			v.put64(0x4010, 0x8000)
			v.put64(0x8000, 901) // Nonleader exec replacement is not authorized.
			v.run(buildProgram(lifecycleConfig(false), 1, 2, -1, -1, -1, abi))
			if len(v.record) != 0 || v.userReads != 0 || v.registerReads != 0 {
				t.Fatal("replacement leader metadata escaped tracking gate")
			}
		})
	}
}
func TestLifecycleExitLastGroupOnce(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			v := lifecycleVM(t)
			code := buildProgram(lifecycleConfig(true), 1, 2, -1, -1, -1, abi)
			v.pidtgid = 1<<32 | 1
			v.put64(0x7008, 1)
			v.run(code)
			if len(v.record) != 0 || v.selectedCookies[0x6000] != 123 {
				t.Fatal("leader exit retired live worker group")
			}
			v.pidtgid = 1<<32 | 2
			v.put64(0x7008, 1)
			v.run(code)
			if len(v.record) != 0 || v.selectedCookies[0x6000] != 123 {
				t.Fatal("worker exit retired live group")
			}
			v.put64(0x7008, 0)
			event := v.run(code)
			if len(v.record) != 184 || event.PIDTGID != 1<<32|2 || v.selectedCookies[0x6000] != 0 || v.userReads != 0 || v.registerReads != 0 {
				t.Fatalf("last group exit %+v", event)
			}
			// Another exiting thread may also reach its tracepoint after live reached0.
			v.pidtgid = 1<<32 | 3
			v.run(code)
			if len(v.record) != 0 {
				t.Fatal("duplicate last-group exit record")
			}
		})
	}
}
func TestLifecycleTracepointIDs(t *testing.T) {
	for _, data := range [][]byte{[]byte("0"), []byte("-1"), []byte("4294967296"), []byte("1 garbage"), nil, bytes.Repeat([]byte("1"), 65)} {
		if _, err := parseTracepointID(data); err == nil {
			t.Fatal("accepted tracepoint id", string(data))
		}
	}
	if id, err := parseTracepointID([]byte("123\n")); err != nil || id != 123 {
		t.Fatal(id, err)
	}
}

func fixtureLifecycleBTF(mode string) []byte {
	strings := []byte{0}
	names := make(map[string]uint32)
	for _, name := range []string{"u64", "u32", "task_struct", "start_boottime", "self_exec_id", "group_leader", "signal", "signal_struct", "atomic_t", "live", "counter", "wrong"} {
		names[name] = uint32(len(strings))
		strings = append(strings, []byte(name)...)
		strings = append(strings, 0)
	}
	signalName, liveName, counterName := names["signal"], names["live"], names["counter"]
	signalType, signalTarget, liveType, counterType := uint32(5), uint32(7), uint32(8), uint32(2)
	signalOffset, liveOffset, counterOffset, taskSize, atomicSize := uint32(192), uint32(64), uint32(0), uint32(32), uint32(4)
	switch mode {
	case "missing_signal":
		signalName = names["wrong"]
	case "signal_integer":
		signalType = 1
	case "wrong_signal_target":
		signalTarget = 4
	case "missing_live":
		liveName = names["wrong"]
	case "live_integer":
		liveType = 2
	case "missing_counter":
		counterName = names["wrong"]
	case "counter64":
		counterType = 1
		atomicSize = 8
	case "unaligned_counter":
		counterOffset = 1
	case "live_bounds":
		liveOffset = 128
	case "typed_load_bound":
		signalOffset = 32768 * 8
		taskSize = 40000
	}
	words := []uint32{names["u64"], 1 << 24, 8, 64, names["u32"], 1 << 24, 4, 32, 0, 2 << 24, 4, names["task_struct"], 4<<24 | 4, taskSize, names["start_boottime"], 1, 0, names["self_exec_id"], 2, 64, names["group_leader"], 3, 128, signalName, signalType, signalOffset, 0, 2 << 24, signalTarget, names["atomic_t"], 4<<24 | 1, atomicSize, counterName, counterType, counterOffset, names["signal_struct"], 4<<24 | 1, 16, liveName, liveType, liveOffset, names["atomic_t"], 8 << 24, 6}
	data := make([]byte, 24+len(words)*4+len(strings))
	binary.LittleEndian.PutUint16(data, 0xeb9f)
	data[2] = 1
	binary.LittleEndian.PutUint32(data[4:], 24)
	binary.LittleEndian.PutUint32(data[12:], uint32(len(words)*4))
	binary.LittleEndian.PutUint32(data[16:], uint32(len(words)*4))
	binary.LittleEndian.PutUint32(data[20:], uint32(len(strings)))
	for i, word := range words {
		binary.LittleEndian.PutUint32(data[24+i*4:], word)
	}
	copy(data[24+len(words)*4:], strings)
	return data
}
func TestLifecycleBTF(t *testing.T) {
	layout, err := decodeTaskLayoutOptions(fixtureLifecycleBTF("valid"), true, true)
	if err != nil {
		t.Fatal(err)
	}
	if layout.signal != 24 || layout.live != 8 || layout.leader != 16 {
		t.Fatal(layout)
	}
	for _, mode := range []string{"missing_signal", "signal_integer", "wrong_signal_target", "missing_live", "live_integer", "missing_counter", "counter64", "unaligned_counter", "live_bounds", "typed_load_bound"} {
		t.Run(mode, func(t *testing.T) {
			if _, err := decodeTaskLayoutOptions(fixtureLifecycleBTF(mode), true, true); err == nil {
				t.Fatal("accepted invalid lifecycle BTF")
			}
		})
	}
}

func TestLifecycleNodeDoesNotFilterCUDA(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			metadata := &Probe{TaskStartOffset: 0, TaskExecOffset: 8, TaskExecSize: 8, TaskGroupLeaderOffset: 16}
			for _, selected := range []bool{false, true} {
				v := lifecycleVM(t)
				v.selectedCookies = nil
				var args [11]uint64
				args[0] = 0x5000
				v.registers(abi, args, 0)
				v.put64(0x5000, 42)
				c := systemProbeConfig(Config{Tag: 1, MemoryRead: &MemoryRead{Size: 8}}, metadata, SystemConfig{Lifecycle: true, SelectedProcesses: selected}, 5)
				event := v.run(buildProgram(c, 1, 2, -1, -1, -1, abi))
				if selected {
					if len(v.record) != 0 || v.userReads != 0 {
						t.Fatal("selected CUDA capture escaped tracking gate")
					}
				} else if !event.MemoryKnown || len(event.Memory) != 8 || v.userReads == 0 {
					t.Fatal("node lifecycle unexpectedly filtered CUDA")
				}
			}
		})
	}
}
