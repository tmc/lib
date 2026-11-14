package bpfprobe

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"testing"
)

// probeVM executes only the BPF subset emitted by buildProgram. Helper calls
// model checked memory and bounded map operations; they do not load kernel BPF.
// This validates wire layout and ABI selection, not verifier admission.
type probeVM struct {
	t                        *testing.T
	mem                      map[uint64]byte
	maps                     map[uint64]map[string][]byte
	next                     uint64
	record                   []byte
	failUpdate               bool
	maxStackDepth            int
	allowNoRecord            bool
	userReadRanges           [][2]uint64
	userReads, registerReads int
	selectedCookies          map[uint64]uint64
	selectedPointers         map[uint64]uint64
	pidtgid                  uint64
	cpu                      uint64
	helpers                  []int32
	mapPointers              map[uint64]struct {
		fd  uint64
		key string
	}
}

func newProbeVM(t *testing.T) *probeVM {
	v := &probeVM{t: t, mem: make(map[uint64]byte), maps: make(map[uint64]map[string][]byte), next: 0x10000, mapPointers: make(map[uint64]struct {
		fd  uint64
		key string
	})}
	for _, fd := range []uint64{2, 3, 4} {
		v.maps[fd] = make(map[string][]byte)
	}
	for i := uint32(0); i < 10; i++ {
		key := make([]byte, 4)
		binary.LittleEndian.PutUint32(key, i)
		v.maps[2][string(key)] = make([]byte, 8)
	}
	v.put64(0x4000, 123)
	v.put64(0x4008, 7)
	return v
}
func (v *probeVM) put(addr uint64, b []byte) {
	for i, x := range b {
		v.mem[addr+uint64(i)] = x
	}
}
func (v *probeVM) put64(addr, x uint64) {
	b := make([]byte, 8)
	binary.LittleEndian.PutUint64(b, x)
	v.put(addr, b)
}
func (v *probeVM) read(addr uint64, n int) ([]byte, bool) {
	b := make([]byte, n)
	for i := range b {
		x, ok := v.mem[addr+uint64(i)]
		if !ok {
			return nil, false
		}
		b[i] = x
	}
	return b, true
}
func (v *probeVM) must(addr uint64, n int) []byte {
	b, ok := v.read(addr, n)
	if !ok {
		v.t.Fatalf("uninitialized memory read %#x size%d", addr, n)
	}
	return b
}
func (v *probeVM) checkStack(addr uint64, n int) {
	if addr < 0x1000 || addr > 0x1200 || uint64(n) > 0x1200-addr {
		v.t.Fatalf("BPF stack access outside512 bytes: %#x size%d", addr, n)
	}
	depth := int(0x1200 - addr)
	if depth > v.maxStackDepth {
		v.maxStackDepth = depth
	}
}

func (v *probeVM) run(code []byte) Event {
	v.record = nil
	v.helpers = nil
	v.userReads = 0
	v.registerReads = 0
	v.userReadRanges = nil
	if v.selectedPointers == nil {
		v.selectedPointers = make(map[uint64]uint64)
	}
	var r [11]uint64
	r[1] = 0x2000
	r[10] = 0x1200
	// Stack bytes are deliberately absent until the program initializes them.
	for a := uint64(0x1000); a < 0x1200; a++ {
		delete(v.mem, a)
	}
	for pc, steps := 0, 0; pc < len(code)/8; pc, steps = pc+1, steps+1 {
		if steps > 10000 {
			v.t.Fatal("BPF execution did not terminate")
		}
		b := code[pc*8:]
		op, d, s := b[0], int(b[1]&15), int(b[1]>>4)
		off := int16(binary.LittleEndian.Uint16(b[2:]))
		imm := int32(binary.LittleEndian.Uint32(b[4:]))
		signed := uint64(int64(imm))
		switch op {
		case 0x18:
			r[d] = uint64(uint32(imm)) | uint64(binary.LittleEndian.Uint32(code[(pc+1)*8+4:]))<<32
			pc++
		case 0xb7:
			r[d] = signed
		case 0xbf:
			r[d] = r[s]
		case 0xbc:
			r[d] = uint64(uint32(r[s]))
		case 0x07:
			r[d] += signed
		case 0x47:
			r[d] |= signed
		case 0x4f:
			r[d] |= r[s]
		case 0x57:
			r[d] &= signed
		case 0x77:
			r[d] >>= uint32(imm)
		case 0x61:
			r[d] = uint64(binary.LittleEndian.Uint32(v.must(r[s]+uint64(int64(off)), 4)))
		case 0x79:
			if r[s] >= 0x2000 && r[s] < 0x2200 {
				v.registerReads++
			}
			if s == 10 {
				v.checkStack(r[s]+uint64(int64(off)), 8)
			}
			r[d] = binary.LittleEndian.Uint64(v.must(r[s]+uint64(int64(off)), 8))
		case 0x7b:
			if d == 10 {
				v.checkStack(r[d]+uint64(int64(off)), 8)
			}
			v.put64(r[d]+uint64(int64(off)), r[s])
		case 0x7a:
			if d == 10 {
				v.checkStack(r[d]+uint64(int64(off)), 8)
			}
			v.put64(r[d]+uint64(int64(off)), signed)
		case 0x62:
			if d == 10 {
				v.checkStack(r[d]+uint64(int64(off)), 4)
			}
			tmp := make([]byte, 4)
			binary.LittleEndian.PutUint32(tmp, uint32(imm))
			v.put(r[d]+uint64(int64(off)), tmp)
		case 0x63:
			if d == 10 {
				v.checkStack(r[d]+uint64(int64(off)), 4)
			}
			tmp := make([]byte, 4)
			binary.LittleEndian.PutUint32(tmp, uint32(r[s]))
			v.put(r[d]+uint64(int64(off)), tmp)
		case 0xdb:
			address := r[d] + uint64(int64(off))
			value := binary.LittleEndian.Uint64(v.must(address, 8))
			if imm == 0xf1 {
				if value == r[0] {
					v.put64(address, r[s])
					if leader, ok := v.selectedPointers[address]; ok {
						v.selectedCookies[leader] = r[s]
					}
				}
				r[0] = value
			} else if imm == 0 {
				v.put64(address, value+r[s])
			} else {
				v.t.Fatal("unknown atomic operation", imm)
			}
			if p, ok := v.mapPointers[address]; ok {
				v.maps[p.fd][p.key] = append([]byte(nil), v.must(address, 8)...)
			}
		case 0x05:
			pc += int(off)
		case 0x15:
			if r[d] == signed {
				pc += int(off)
			}
		case 0x5d:
			if r[d] != r[s] {
				pc += int(off)
			}
		case 0x55:
			if r[d] != signed {
				pc += int(off)
			}
		case 0x25:
			if r[d] > signed {
				pc += int(off)
			}
		case 0x75:
			if int64(r[d]) >= int64(imm) {
				pc += int(off)
			}
		case 0xad:
			if r[d] < r[s] {
				pc += int(off)
			}
		case 0x85:
			result := uint64(0)
			v.helpers = append(v.helpers, imm)
			switch imm {
			case 158:
				result = 0x4000
			case 156:
				if r[1] != 5 || r[3] != 0 || r[4] != 0 {
					v.t.Fatal("selector helper arguments", r)
				}
				if cookie, ok := v.selectedCookies[r[2]]; ok {
					v.next += 64
					v.put64(v.next, cookie)
					v.selectedPointers[v.next] = r[2]
					result = v.next
				}
			case 5:
				result = 100
			case 8:
				result = v.cpu
			case 35:
				result = 0x4000
			case 14:
				result = 1<<32 | 2
				if v.pidtgid != 0 {
					result = v.pidtgid
				}
			case 112, 113:
				if imm == 112 {
					v.userReadRanges = append(v.userReadRanges, [2]uint64{r[3], r[2]})
					v.userReads++
				}
				v.checkStack(r[1], int(r[2]))
				b, ok := v.read(r[3], int(r[2]))
				if !ok {
					result = ^uint64(0)
					b = make([]byte, int(r[2]))
				}
				v.put(r[1], b)
			case 130:
				v.checkStack(r[2], int(r[3]))
				v.record = append([]byte(nil), v.must(r[2], int(r[3]))...)
			case 1, 2, 3:
				fd := r[1]
				size := 4
				if fd == 3 {
					size = 40
				} else if fd == 4 {
					size = 32
				}
				key := string(v.must(r[2], size))
				m, ok := v.maps[fd]
				if !ok {
					v.t.Fatalf("unknown map %d", fd)
				}
				if imm == 1 {
					if value, ok := m[key]; ok {
						v.next += 64
						v.put(v.next, value)
						result = v.next
						v.mapPointers[v.next] = struct {
							fd  uint64
							key string
						}{fd, key}
					}
				}
				if imm == 2 {
					if v.failUpdate {
						result = ^uint64(0)
					} else {
						m[key] = append([]byte(nil), v.must(r[3], 8)...)
					}
				}
				if imm == 3 {
					if _, ok := m[key]; !ok {
						result = ^uint64(0)
					} else {
						delete(m, key)
					}
				}
			default:
				v.t.Fatalf("unsupported helper %d", imm)
			}
			for i := 1; i <= 5; i++ {
				r[i] = 0xdeadbeef
			}
			r[0] = result
		case 0x95:
			if len(v.record) == 0 && v.allowNoRecord {
				return Event{}
			}
			e, err := DecodeEvent(v.record)
			if err != nil {
				v.t.Fatal(err)
			}
			return e
		default:
			v.t.Fatalf("unsupported opcode %#x at %d", op, pc)
		}
	}
	v.t.Fatal("program did not exit")
	return Event{}
}

func testABIs() map[string]registerABI {
	return map[string]registerABI{
		"amd64": {80, 152, 128, 8, []int16{112, 104, 96, 88, 72, 64}},
		"arm64": {0, 248, 256, 0, []int16{0, 8, 16, 24, 32, 40, 48, 56}},
	}
}
func (v *probeVM) registers(abi registerABI, args [11]uint64, ret uint64) {
	for i := uint64(0); i < 272; i += 8 {
		v.put64(0x2000+i, 0)
	}
	for i, off := range abi.args {
		v.put64(0x2000+uint64(off), args[i])
	}
	v.put64(0x2000+uint64(abi.sp), 0x3000)
	v.put64(0x2000+uint64(abi.ip), 0xdead)
	for i := len(abi.args); i < 11; i++ {
		v.put64(0x3000+uint64(abi.stack)+uint64((i-len(abi.args))*8), args[i])
	}
	// arm64 return register aliases argument zero; only set it for return tests.
	if ret != 0 {
		v.put64(0x2000+uint64(abi.ret), ret)
	}
}
func testProgram(c Config, abi registerABI) []byte {
	c.generationOffset = 0
	c.execOffset = 8
	c.execSize = 8
	c.processLeaderOffset = 16
	return buildProgram(c, 1, 2, 3, 4, -1, abi)
}

func TestProgramArgumentMemory(t *testing.T) {
	for name, abi := range testABIs() {
		for _, arg := range []uint8{0, 7, 10} {
			t.Run(fmt.Sprintf("%s/arg%d", name, arg), func(t *testing.T) {
				v := newProbeVM(t)
				var args [11]uint64
				for i := range args {
					args[i] = uint64(i + 10)
				}
				args[arg] = 0x5000
				want := bytes.Repeat([]byte{0xa5}, 64)
				v.put(0x5008, want)
				v.registers(abi, args, 0)
				e := v.run(testProgram(Config{Tag: 17, MemoryRead: &MemoryRead{Argument: arg, Offset: 8, Size: 64}}, abi))
				if !e.MemoryRequested || !e.MemoryKnown || e.MemoryError != 0 || !bytes.Equal(e.Memory, want) || e.Arguments != args || e.ArgumentsMask != 0x7ff || e.Tag != 17 || !e.ThreadGenerationKnown || e.ThreadGeneration != 123 || e.ExecID != 7 {
					t.Fatalf("event: %+v", e)
				}
			})
		}
	}
}
func TestProgramMemoryFailures(t *testing.T) {
	for name, abi := range testABIs() {
		for _, overflow := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/overflow%v", name, overflow), func(t *testing.T) {
				v := newProbeVM(t)
				var args [11]uint64
				args[0] = 0x5000
				if overflow {
					args[0] = ^uint64(0) - 3
					v.put(4, make([]byte, 8))
				}
				v.registers(abi, args, 0)
				e := v.run(testProgram(Config{MemoryRead: &MemoryRead{Size: 8, Offset: 8}}, abi))
				if !e.MemoryRequested || e.MemoryKnown || e.MemoryError != 4 || len(e.Memory) != 0 {
					t.Fatalf("event: %+v", e)
				}
			})
		}
	}
}
func TestProgramReturnMemory(t *testing.T) {
	for name, abi := range testABIs() {
		for _, arg := range []uint8{0, 7, 10} {
			for _, status := range []uint64{0, 1} {
				t.Run(fmt.Sprintf("%s/arg%d/status%d", name, arg, status), func(t *testing.T) {
					v := newProbeVM(t)
					var args [11]uint64
					args[arg] = 0x5000
					v.registers(abi, args, 0)
					c := Config{CorrelationTag: 77, MemoryRead: &MemoryRead{Argument: arg, Size: 64, AtReturn: true, SuccessOnly: true}}
					entry := v.run(testProgram(c, abi))
					if entry.MemoryRequested || entry.MemoryKnown {
						t.Fatalf("entry: %+v", entry)
					}
					want := bytes.Repeat([]byte{0x31}, 64)
					v.put(0x5000, want)
					v.registers(abi, [11]uint64{}, 0)
					v.put64(0x2000+uint64(abi.ret), status)
					c.Return = true
					e := v.run(testProgram(c, abi))
					if !e.ReturnKnown || !e.MemoryRequested || e.MemoryKnown != (status == 0) || e.OutputKnown || e.MemoryError != 0 {
						t.Fatalf("return: %+v", e)
					}
					if status == 0 && !bytes.Equal(e.Memory, want) {
						t.Fatalf("memory %x", e.Memory)
					}
					if len(v.maps[3]) != 0 || len(v.maps[4]) != 0 {
						t.Fatal("return leaked binding")
					}
				})
			}
		}
	}
}
func TestProgramLegacyOutputArgument(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			v := newProbeVM(t)
			var args [11]uint64
			args[10] = 0x5000
			v.registers(abi, args, 0)
			c := Config{CorrelationTag: 9, OutputPointer: true, OutputArgument: 10}
			v.run(testProgram(c, abi))
			v.put64(0x5000, 0xbeef)
			v.registers(abi, [11]uint64{}, 0)
			v.put64(0x2000+uint64(abi.ret), 0)
			c.Return = true
			e := v.run(testProgram(c, abi))
			if !e.OutputKnown || e.Output != 0xbeef || len(v.record) != 168 {
				t.Fatalf("event: %+v", e)
			}
		})
	}
}

func TestProgramReturnStateFailures(t *testing.T) {
	for name, abi := range testABIs() {
		for _, mode := range []string{"missing", "unreadable", "overflow", "map_failure", "generation_unknown", "exec_changed"} {
			t.Run(name+"/"+mode, func(t *testing.T) {
				v := newProbeVM(t)
				var args [11]uint64
				args[0] = 0x5000
				v.registers(abi, args, 0)
				c := Config{CorrelationTag: 12, MemoryRead: &MemoryRead{Size: 8, AtReturn: true, SuccessOnly: true}}
				switch mode {
				case "missing":
				case "overflow":
					for i := 0; i < 10; i++ {
						v.run(testProgram(c, abi))
					}
				case "map_failure":
					v.failUpdate = true
					v.run(testProgram(c, abi))
				default:
					v.run(testProgram(c, abi))
				}
				if mode == "generation_unknown" {
					v.put64(0x4000, 0)
				}
				if mode == "exec_changed" {
					v.put64(0x4008, 8)
				}
				v.registers(abi, [11]uint64{}, 0)
				v.put64(0x2000+uint64(abi.ret), 0)
				c.Return = true
				e := v.run(testProgram(c, abi))
				want := uint32(1)
				switch mode {
				case "unreadable":
					want = 4
				case "overflow":
					want = 2
				case "map_failure":
					want = 1
				case "generation_unknown":
					want = 0
				}
				if e.MemoryKnown || e.MemoryError != want {
					t.Fatalf("event: %+v, want error %d", e, want)
				}
				if mode == "generation_unknown" && e.ThreadGenerationKnown {
					t.Fatal("invented generation")
				}
			})
		}
	}
}

func TestProgramNestedReturnOrder(t *testing.T) {
	for name, abi := range testABIs() {
		t.Run(name, func(t *testing.T) {
			v := newProbeVM(t)
			c := Config{CorrelationTag: 5, MemoryRead: &MemoryRead{Size: 8, AtReturn: true}}
			var args [11]uint64
			for _, ptr := range []uint64{0x5000, 0x6000} {
				args[0] = ptr
				v.registers(abi, args, 0)
				v.run(testProgram(c, abi))
				v.put64(ptr, ptr+1)
			}
			c.Return = true
			for _, want := range []uint64{0x6001, 0x5001} {
				v.registers(abi, [11]uint64{}, 0)
				v.put64(0x2000+uint64(abi.ret), 0)
				e := v.run(testProgram(c, abi))
				if !e.MemoryKnown || binary.LittleEndian.Uint64(e.Memory) != want {
					t.Fatalf("event: %+v", e)
				}
			}
			if len(v.maps[3]) != 0 || len(v.maps[4]) != 0 {
				t.Fatal("nested binding leak")
			}
		})
	}
}

func TestProgramProcessGeneration(t *testing.T) {
	for name, abi := range testABIs() {
		for _, typed := range []bool{false, true} {
			for _, mode := range []string{"known", "pointer_unreadable", "leader_unreadable", "zero", "null"} {
				t.Run(fmt.Sprintf("%s/typed%v/%s", name, typed, mode), func(t *testing.T) {
					v := newProbeVM(t)
					var args [11]uint64
					args[0] = 0x5000
					v.put(0x5000, bytes.Repeat([]byte{9}, 64))
					v.registers(abi, args, 0)
					v.put64(0x4010, 0x6000)
					v.put64(0x6000, 900)
					switch mode {
					case "pointer_unreadable":
						for i := uint64(0); i < 8; i++ {
							delete(v.mem, 0x4010+i)
						}
					case "leader_unreadable":
						for i := uint64(0); i < 8; i++ {
							delete(v.mem, 0x6000+i)
						}
					case "zero":
						v.put64(0x6000, 0)
					case "null":
						v.put64(0x4010, 0)
					}
					c := Config{ProcessGeneration: true}
					if typed {
						c.MemoryRead = &MemoryRead{Size: 64}
					}
					e := v.run(testProgram(c, abi))
					known := mode == "known"
					if !e.ProcessGenerationRequested || e.ProcessGenerationKnown != known || e.ThreadGeneration != 123 || !e.ThreadGenerationKnown {
						t.Fatalf("identity %+v", e)
					}
					if known {
						if e.ProcessGeneration != 900 || e.ProcessGenerationError != 0 {
							t.Fatalf("leader %+v", e)
						}
					} else if e.ProcessGeneration != 0 || e.ProcessGenerationError != 1 {
						t.Fatalf("unknown leader %+v", e)
					}
					size := 184
					if typed {
						size = 256
						if !e.MemoryKnown || len(e.Memory) != 64 {
							t.Fatalf("memory %+v", e)
						}
					}
					if len(v.record) != size {
						t.Fatal("wrong wire size", len(v.record))
					}
					key := make([]byte, 4)
					binary.LittleEndian.PutUint32(key, 9)
					count := binary.LittleEndian.Uint64(v.maps[2][string(key)])
					want := uint64(0)
					if !known {
						want = 1
					}
					if count != want {
						t.Fatal("identity failure count", count, want)
					}
				})
			}
		}
	}
}

func TestProgramLargeMemory(t *testing.T) {
	for name, abi := range testABIs() {
		for _, size := range []uint16{65, 72, 128} {
			for _, leader := range []bool{false, true} {
				for _, paired := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s/size%d/leader%v/paired%v", name, size, leader, paired), func(t *testing.T) {
						v := newProbeVM(t)
						var args [11]uint64
						args[10] = 0x5000
						v.registers(abi, args, 0)
						v.put64(0x4010, 0x6000)
						v.put64(0x6000, 900)
						want := make([]byte, int(size))
						for i := range want {
							want[i] = byte(i + 1)
						}
						v.put(0x5008, want)
						c := Config{ProcessGeneration: leader, MemoryRead: &MemoryRead{Argument: 10, Offset: 8, Size: size, AtReturn: paired, SuccessOnly: paired}}
						if paired {
							c.CorrelationTag = 88
						}
						e := v.run(testProgram(c, abi))
						if paired {
							if e.MemoryRequested || e.MemoryKnown {
								t.Fatalf("entry %+v", e)
							}
							v.registers(abi, [11]uint64{}, 0)
							v.put64(0x2000+uint64(abi.ret), 0)
							c.Return = true
							e = v.run(testProgram(c, abi))
						}
						if !e.MemoryRequested || !e.MemoryKnown || e.MemoryError != 0 || !bytes.Equal(e.Memory, want) {
							t.Fatalf("read %+v", e)
						}
						expectedSize := 304
						if leader {
							expectedSize = 320
							if !e.ProcessGenerationKnown || e.ProcessGeneration != 900 {
								t.Fatalf("leader %+v", e)
							}
						}
						if len(v.record) != expectedSize {
							t.Fatal("wrong record size", len(v.record), expectedSize)
						}
						if v.maxStackDepth > 376 {
							t.Fatal("unexpected stack growth", v.maxStackDepth)
						}
						if paired && len(v.maps[3]) != 0 {
							t.Fatal("return pointer binding leak")
						}
					})
				}
			}
		}
	}
}

func TestProgramSelectedBeforeObservation(t *testing.T) {
	for name, abi := range testABIs() {
		for _, mode := range []string{"allowed", "absent", "zero_cookie", "pid_reused", "child", "task_address_reused", "null_leader"} {
			t.Run(name+"/"+mode, func(t *testing.T) {
				v := newProbeVM(t)
				v.allowNoRecord = true
				var args [11]uint64
				args[0] = 0x5000
				v.registers(abi, args, 0)
				v.put(0x5000, bytes.Repeat([]byte{9}, 128))
				v.put64(0x4010, 0x6000)
				v.put64(0x6000, 900)
				v.selectedCookies = map[uint64]uint64{0x6000: 123}
				switch mode {
				case "absent":
					v.selectedCookies = nil
				case "zero_cookie":
					v.selectedCookies[0x6000] = 0
				case "pid_reused", "child":
					v.put64(0x4010, 0x7000)
					v.put64(0x7000, 901)
				case "task_address_reused":
					delete(v.selectedCookies, 0x6000)
					v.put64(0x6000, 901)
				case "null_leader":
					v.put64(0x4010, 0)
				}
				c := Config{ProcessGeneration: true, selectedProcesses: true, selectionFD: 5, MemoryRead: &MemoryRead{Size: 128}}
				e := v.run(testProgram(c, abi))
				if len(v.helpers) == 0 || v.helpers[0] != 158 {
					t.Fatal("selector did not run first", v.helpers)
				}
				if mode == "allowed" {
					if !e.MemoryKnown || len(e.Memory) != 128 || v.userReads == 0 || v.registerReads == 0 {
						t.Fatalf("allowed event %+v", e)
					}
				} else if len(v.record) != 0 || v.userReads != 0 || v.registerReads != 0 {
					t.Fatalf("unselected task was observed: record%d user%d regs%d", len(v.record), v.userReads, v.registerReads)
				}
			})
		}
	}
}

func TestProgramCPUFilter(t *testing.T) {
	tests := []struct {
		name   string
		filter bool
		cpu    uint64
		want   bool
	}{
		{"unfiltered", false, 4, true},
		{"own CPU", true, 3, true},
		{"other CPU", true, 4, false},
		{"CPU zero is not unfiltered", true, 0, false},
	}
	for name, abi := range testABIs() {
		for _, tt := range tests {
			t.Run(name+"/"+tt.name, func(t *testing.T) {
				v := newProbeVM(t)
				v.allowNoRecord = true
				v.cpu = tt.cpu
				var args [11]uint64
				v.registers(abi, args, 0)
				e := v.run(testProgram(Config{Tag: 9, cpuFilter: tt.filter, cpu: 3}, abi))
				if got := len(v.record) != 0; got != tt.want {
					t.Fatalf("recorded %v, want %v (helpers %v)", got, tt.want, v.helpers)
				}
				if tt.want {
					if e.Tag != 9 {
						t.Fatalf("event %+v", e)
					}
					return
				}
				if len(v.helpers) != 1 || v.helpers[0] != 8 || v.userReads != 0 || v.registerReads != 0 {
					t.Fatalf("other CPU observed: helpers %v user%d regs%d", v.helpers, v.userReads, v.registerReads)
				}
			})
		}
	}
}
