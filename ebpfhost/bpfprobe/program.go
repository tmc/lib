package bpfprobe

import (
	"encoding/binary"
	"fmt"
)

type registerABI struct {
	ret, sp, ip int16
	stack       int32
	args        []int16
}

func buildProgram(c Config, ringFD, countFD, outputFD, depthFD, stackFD int, abi registerABI) []byte {
	tag, returning, outputPointer := c.Tag, c.Return, c.OutputPointer
	pair, tgid := c.CorrelationTag, c.TGID
	generationOffset, execOffset, execSize := c.generationOffset, c.execOffset, c.execSize
	userStack := c.UserStack
	returnRegisterOffset, stackPointerOffset, instructionPointerOffset := abi.ret, abi.sp, abi.ip
	stackArgumentOffset, argumentRegisterOffsets := abi.stack, abi.args
	memory := c.MemoryRead
	arguments := argumentMask(c)
	stateRead := outputPointer || memory != nil && memory.AtReturn
	// Keep the legacy record at the beginning of the extended record. All
	// original frame references move together below the optional memory footer.
	shift := int16(0)
	recordSize := int32(168)
	memoryFooter := int16(0)
	if memory != nil {
		memoryFooter = 72
		if memory.Size > 64 {
			memoryFooter = 136
		}
		shift = memoryFooter
		recordSize += int32(memoryFooter)
	}
	identityShift := int16(0)
	if c.ProcessGeneration {
		identityShift = 16
		shift += 16
		recordSize += 16
	}

	var out []byte
	labels := make(map[string]int)
	type fixup struct {
		index int
		label string
	}
	var fixups []fixup
	rawEmit := func(code, dst, src byte, offset int16, imm int32) {
		b := make([]byte, 8)
		b[0] = code
		b[1] = dst | src<<4
		binary.LittleEndian.PutUint16(b[2:], uint16(offset))
		binary.LittleEndian.PutUint32(b[4:], uint32(imm))
		out = append(out, b...)
	}
	emit := func(code, dst, src byte, offset int16, imm int32) {
		if (code == 0x79 && src == 10) || ((code == 0x7b || code == 0x62 || code == 0x63) && dst == 10) {
			offset -= shift
		}
		if code == 0x07 && imm <= -16 {
			imm -= int32(shift)
		}
		rawEmit(code, dst, src, offset, imm)
	}
	memoryEmit := func(code, dst, src byte, offset int16, imm int32) {
		if (code == 0x79 && src == 10) || ((code == 0x7a || code == 0x7b) && dst == 10) {
			offset -= identityShift
		}
		if code == 0x07 && imm < 0 {
			imm -= int32(identityShift)
		}
		rawEmit(code, dst, src, offset, imm)
	}
	imm64 := func(dst byte, src byte, value uint64) {
		emit(0x18, dst, src, 0, int32(value))
		emit(0, 0, 0, 0, int32(value>>32))
	}
	label := func(name string) { labels[name] = len(out) / 8 }
	jump := func(code, dst, src byte, imm int32, name string) {
		fixups = append(fixups, fixup{len(out) / 8, name})
		emit(code, dst, src, 0, imm)
	}
	if memory != nil {
		for offset := -memoryFooter; offset < 0; offset += 8 {
			memoryEmit(0x7a, 10, 0, offset, 0)
		}
		if memory.AtReturn == returning {
			memoryEmit(0x7a, 10, 0, -8, int32(memory.Size)|1<<16)
		}
	}
	emit(0xb7, 9, 0, 0, 0) // output acquisition flags survive helper calls
	emit(0xbf, 6, 1, 0, 0) // preserve pt_regs
	if c.cpuFilter {
		emit(0x85, 0, 0, 0, 8) // bpf_get_smp_processor_id
		jump(0x55, 0, 0, int32(c.cpu), "exit")
	}
	if c.selectedProcesses {
		// Preserve the verifier's task_struct pointer type. probe_read_kernel
		// would turn group_leader into an untyped scalar and cannot be used here.
		emit(0x85, 0, 0, 0, 158) // bpf_get_current_task_btf
		emit(0x79, 2, 0, int16(c.processLeaderOffset), 0)
		jump(0x15, 2, 0, 0, "exit")
		imm64(1, 1, uint64(c.selectionFD))
		emit(0xb7, 3, 0, 0, 0)
		emit(0xb7, 4, 0, 0, 0)
		emit(0x85, 0, 0, 0, 156) // bpf_task_storage_get, no CREATE
		jump(0x15, 0, 0, 0, "exit")
		if c.lifecycleExit {
			emit(0xbf, 8, 0, 0, 0) // shared cookie pointer for exit claim
		}
		emit(0x79, 0, 0, 0, 0)
		jump(0x15, 0, 0, 0, "exit")
		if c.lifecycleExit {
			emit(0xbf, 7, 0, 0, 0) // expected nonzero cookie
			emit(0x85, 0, 0, 0, 158)
			emit(0x79, 2, 0, int16(c.signalOffset), 0)
			jump(0x15, 2, 0, 0, "exit")
			emit(0x61, 0, 2, int16(c.signalLiveOffset), 0)
			jump(0x55, 0, 0, 0, "exit") // last thread group exit, not just leader exit
			emit(0xbf, 0, 7, 0, 0)
			emit(0xb7, 1, 0, 0, 0)
			emit(0xdb, 8, 1, 0, 0xf1) // atomic cookie compare/exchange ->0, one exit claim
			jump(0x5d, 0, 7, 0, "exit")
		}
	}

	emit(0x85, 0, 0, 0, 5)
	emit(0x7b, 10, 0, -168, 0) // ktime
	emit(0x62, 10, 0, -24, 0)
	emit(0x62, 10, 0, -20, 0)
	emit(0x85, 0, 0, 0, 35)
	emit(0xbf, 3, 0, 0, 0)
	emit(0x07, 3, 0, 0, int32(generationOffset))
	emit(0xbf, 1, 10, 0, 0)
	emit(0x07, 1, 0, 0, -24)
	emit(0xb7, 2, 0, 0, 8)
	emit(0x85, 0, 0, 0, 113)
	jump(0x55, 0, 0, 0, "generationmissing")
	emit(0x79, 0, 10, -24, 0)
	jump(0x55, 0, 0, 0, "generationdone")
	label("generationmissing")
	emit(0xb7, 9, 0, 0, 1<<22)
	label("generationdone")
	emit(0x62, 10, 0, -16, 0)
	emit(0x62, 10, 0, -12, 0)
	emit(0x85, 0, 0, 0, 35)
	emit(0xbf, 3, 0, 0, 0)
	emit(0x07, 3, 0, 0, int32(execOffset))
	emit(0xbf, 1, 10, 0, 0)
	emit(0x07, 1, 0, 0, -16)
	emit(0xb7, 2, 0, 0, int32(execSize))
	emit(0x85, 0, 0, 0, 113)
	jump(0x15, 0, 0, 0, "execdone")
	emit(0x47, 9, 0, 0, 1<<23)
	label("execdone")

	if c.ProcessGeneration {
		rawEmit(0x7a, 10, 0, -16, 0)
		rawEmit(0x7a, 10, 0, -8, 1)
		emit(0x85, 0, 0, 0, 35)
		emit(0xbf, 3, 0, 0, 0)
		emit(0x07, 3, 0, 0, int32(c.processLeaderOffset))
		emit(0xbf, 1, 10, 0, 0)
		emit(0x07, 1, 0, 0, -224)
		emit(0xb7, 2, 0, 0, 8)
		emit(0x85, 0, 0, 0, 113)
		jump(0x55, 0, 0, 0, "leaderunknown")
		emit(0x79, 3, 10, -224, 0)
		jump(0x15, 3, 0, 0, "leaderunknown")
		emit(0x07, 3, 0, 0, int32(generationOffset))
		emit(0xbf, 1, 10, 0, 0)
		rawEmit(0x07, 1, 0, 0, -16)
		emit(0xb7, 2, 0, 0, 8)
		emit(0x85, 0, 0, 0, 113)
		jump(0x55, 0, 0, 0, "leaderunknown")
		rawEmit(0x79, 0, 10, -16, 0)
		jump(0x15, 0, 0, 0, "leaderunknown")
		rawEmit(0x7a, 10, 0, -8, 3)
		jump(0x05, 0, 0, 0, "leaderdone")
		label("leaderunknown")
		rawEmit(0x7a, 10, 0, -16, 0)
		rawEmit(0x7a, 10, 0, -8, 5)
		label("leaderdone")
	}
	emit(0x85, 0, 0, 0, 14)
	if tgid != 0 {
		emit(0xbf, 1, 0, 0, 0)
		emit(0x77, 1, 0, 0, 32)
		jump(0x55, 1, 0, int32(tgid), "exit")
	}
	emit(0x7b, 10, 0, -160, 0) // pid/tgid
	imm64(1, 0, tag)
	emit(0x7b, 10, 1, -152, 0)
	// Initialize the complete argument area before optional user-memory reads.
	emit(0xb7, 1, 0, 0, 0)
	for i := 0; i < 11; i++ {
		emit(0x7b, 10, 1, int16(-144+8*i), 0)
	}

	if stateRead {
		jump(0x55, 9, 0, 0, "outputdone")
		lookup := func(fd int, key int32) {
			imm64(1, 1, uint64(fd))
			emit(0xbf, 2, 10, 0, 0)
			emit(0x07, 2, 0, 0, key)
			emit(0x85, 0, 0, 0, 1)
		}
		update := func(fd int, key, value int32) {
			imm64(1, 1, uint64(fd))
			emit(0xbf, 2, 10, 0, 0)
			emit(0x07, 2, 0, 0, key)
			emit(0xbf, 3, 10, 0, 0)
			emit(0x07, 3, 0, 0, value)
			emit(0xb7, 4, 0, 0, 0)
			emit(0x85, 0, 0, 0, 2)
		}
		remove := func(fd int, key int32) {
			imm64(1, 1, uint64(fd))
			emit(0xbf, 2, 10, 0, 0)
			emit(0x07, 2, 0, 0, key)
			emit(0x85, 0, 0, 0, 3)
		}
		// PID/TGID and explicit entry/return pair key, followed by nesting depth.
		emit(0x79, 1, 10, -160, 0)
		emit(0x7b, 10, 1, -208, 0)
		emit(0x79, 1, 10, -24, 0)
		emit(0x7b, 10, 1, -200, 0)
		emit(0x79, 1, 10, -16, 0)
		emit(0x7b, 10, 1, -192, 0)
		imm64(1, 0, pair)
		emit(0x7b, 10, 1, -184, 0)
		lookup(depthFD, -208)
		if !returning {
			emit(0xb7, 8, 0, 0, 1)
			jump(0x15, 0, 0, 0, "newdepth")
			emit(0x79, 8, 0, 0, 0)
			emit(0x07, 8, 0, 0, 1)
			label("newdepth")
			emit(0x7b, 10, 8, -216, 0)
			update(depthFD, -208, -216)
			jump(0x55, 0, 0, 0, "maperror")
			jump(0x25, 8, 0, 8, "overflow")
			emit(0x7b, 10, 8, -176, 0)
			argument := int(c.OutputArgument)
			if memory != nil {
				argument = int(memory.Argument)
			}
			if argument < len(argumentRegisterOffsets) {
				emit(0x79, 1, 6, argumentRegisterOffsets[argument], 0)
				emit(0x7b, 10, 1, -224, 0)
			} else {
				emit(0xbf, 1, 10, 0, 0)
				emit(0x07, 1, 0, 0, -224)
				emit(0xb7, 2, 0, 0, 8)
				emit(0x79, 3, 6, stackPointerOffset, 0)
				emit(0x07, 3, 0, 0, stackArgumentOffset+int32((argument-len(argumentRegisterOffsets))*8))
				emit(0x85, 0, 0, 0, 112)
				jump(0x55, 0, 0, 0, "unreadable")
			}
			update(outputFD, -208, -224)
			jump(0x55, 0, 0, 0, "maperror")
			jump(0x05, 0, 0, 0, "outputdone")
		} else {
			jump(0x15, 0, 0, 0, "missing")
			emit(0x79, 8, 0, 0, 0)
			jump(0x15, 8, 0, 0, "missing")
			emit(0xbf, 7, 8, 0, 0)
			emit(0x07, 7, 0, 0, -1)
			emit(0x7b, 10, 7, -216, 0)
			jump(0x15, 7, 0, 0, "deletedepth")
			update(depthFD, -208, -216)
			jump(0x55, 0, 0, 0, "maperror")
			jump(0x05, 0, 0, 0, "depthdone")
			label("deletedepth")
			remove(depthFD, -208)
			jump(0x55, 0, 0, 0, "maperror")
			label("depthdone")
			jump(0x25, 8, 0, 8, "overflow")
			emit(0x7b, 10, 8, -176, 0)
			lookup(outputFD, -208)
			jump(0x15, 0, 0, 0, "missing")
			emit(0x79, 7, 0, 0, 0)
			remove(outputFD, -208)
			jump(0x55, 0, 0, 0, "maperror")
			if memory == nil || memory.SuccessOnly {
				emit(0x79, 0, 6, returnRegisterOffset, 0)
				emit(0xbc, 0, 0, 0, 0)
				jump(0x55, 0, 0, 0, "outputdone")
			}
			emit(0xbf, 1, 10, 0, 0)
			if memory == nil {
				emit(0x07, 1, 0, 0, -144)
				emit(0xb7, 2, 0, 0, 8)
			} else {
				memoryEmit(0x07, 1, 0, 0, -int32(memoryFooter))
				emit(0xb7, 2, 0, 0, int32(memory.Size))
			}
			emit(0xbf, 3, 7, 0, 0)
			if memory != nil {
				emit(0xbf, 0, 3, 0, 0)
				emit(0x07, 3, 0, 0, int32(memory.Offset))
				jump(0xad, 3, 0, 0, "unreadable")
			}
			emit(0x85, 0, 0, 0, 112)
			jump(0x55, 0, 0, 0, "unreadable")
			if memory == nil {
				emit(0xb7, 9, 0, 0, 1<<17)
			} else {
				memoryEmit(0x7a, 10, 0, -8, int32(memory.Size)|1<<16|1<<17)
			}
			jump(0x05, 0, 0, 0, "outputdone")
		}
		if returning {
			label("missing")
			emit(0xb7, 9, 0, 0, 1<<18)
			jump(0x05, 0, 0, 0, "outputdone")
		}
		label("overflow")
		emit(0xb7, 9, 0, 0, 1<<19)
		jump(0x05, 0, 0, 0, "outputdone")
		label("unreadable")
		emit(0xb7, 9, 0, 0, 1<<20)
		jump(0x05, 0, 0, 0, "outputdone")
		label("maperror")
		emit(0xb7, 9, 0, 0, 1<<21)
		label("outputdone")
	}
	if c.lifecycle {
		emit(0xb7, 1, 0, 0, 0)
	} else if returning {
		emit(0xb7, 1, 0, 0, 1<<16)
	} else {
		offsets := argumentRegisterOffsets
		known := arguments & uint16((1<<len(offsets))-1)
		for i, offset := range offsets {
			if arguments&(1<<i) == 0 {
				continue
			}
			emit(0x79, 1, 6, offset, 0)
			emit(0x7b, 10, 1, int16(-144+8*i), 0)
		}
		emit(0xb7, 7, 0, 0, int32(known))
		stackMask := arguments & ^uint16((1<<len(offsets))-1)
		if stackMask != 0 {
			emit(0x79, 8, 6, stackPointerOffset, 0)
			for i := len(offsets); i < 11; {
				if arguments&(1<<i) == 0 {
					i++
					continue
				}
				first := i
				bits := uint16(0)
				for i < 11 && arguments&(1<<i) != 0 {
					bits |= 1 << i
					i++
				}
				emit(0xbf, 1, 10, 0, 0)
				emit(0x07, 1, 0, 0, int32(-144+8*first))
				emit(0xb7, 2, 0, 0, int32(8*(i-first)))
				emit(0xbf, 3, 8, 0, 0)
				emit(0x07, 3, 0, 0, stackArgumentOffset+int32(8*(first-len(offsets))))
				emit(0x85, 0, 0, 0, 112)
				emit(0x55, 0, 0, 1, 0)
				emit(0x47, 7, 0, 0, int32(bits))
			}
		}
		emit(0xbf, 1, 7, 0, 0)
	}
	emit(0x4f, 1, 9, 0, 0)
	emit(0x7b, 10, 1, -32, 0) // argument and output presence flags
	if memory != nil && !memory.AtReturn {
		emit(0xbf, 0, 1, 0, 0)
		emit(0x57, 0, 0, 0, 1<<memory.Argument)
		jump(0x15, 0, 0, 0, "memoryunreadable")
		emit(0x79, 3, 10, int16(-144+8*int(memory.Argument)), 0)
		emit(0xbf, 0, 3, 0, 0)
		emit(0x07, 3, 0, 0, int32(memory.Offset))
		jump(0xad, 3, 0, 0, "memoryunreadable")
		emit(0xbf, 1, 10, 0, 0)
		memoryEmit(0x07, 1, 0, 0, -int32(memoryFooter))
		emit(0xb7, 2, 0, 0, int32(memory.Size))
		emit(0x85, 0, 0, 0, 112)
		jump(0x55, 0, 0, 0, "memoryunreadable")
		memoryEmit(0x7a, 10, 0, -8, int32(memory.Size)|1<<16|1<<17)
		jump(0x05, 0, 0, 0, "memorydone")
		label("memoryunreadable")
		emit(0x47, 9, 0, 0, 1<<20)
		label("memorydone")
	}
	if memory != nil && memory.AtReturn == returning {
		emit(0xbf, 0, 9, 0, 0)
		emit(0x57, 0, 0, 0, 15<<18)
		memoryEmit(0x79, 1, 10, -8, 0)
		emit(0x4f, 1, 0, 0, 0)
		memoryEmit(0x7b, 10, 1, -8, 0)
	}
	emit(0x79, 1, 10, -32, 0)
	emit(0x4f, 1, 9, 0, 0)
	emit(0x7b, 10, 1, -32, 0)
	for i, offset := range []int16{returnRegisterOffset, stackPointerOffset, instructionPointerOffset} {
		if c.lifecycle || !returning && (arguments == 0 || i == 0 && arguments != 0x7ff) {
			emit(0xb7, 1, 0, 0, 0)
		} else {
			emit(0x79, 1, 6, offset, 0)
		}
		emit(0x7b, 10, 1, int16(-56+8*i), 0)
	}

	// An explicit requested bit distinguishes omitted collection from failure.
	emit(0xb7, 0, 0, 0, -1)
	emit(0x7b, 10, 0, -8, 0)
	if userStack {
		emit(0xbf, 1, 6, 0, 0)
		imm64(2, 1, uint64(stackFD))
		emit(0xb7, 3, 0, 0, 256)
		emit(0x85, 0, 0, 0, 27)
		emit(0x7b, 10, 0, -8, 0)
		jump(0x75, 0, 0, 0, "stackok")
		emit(0x47, 9, 0, 0, 1<<25)
		label("stackok")
		emit(0x79, 1, 10, -32, 0)
		emit(0x47, 1, 0, 0, 1<<24)
		emit(0x4f, 1, 9, 0, 0)
		emit(0x7b, 10, 1, -32, 0)
	}
	imm64(1, 1, uint64(ringFD))
	emit(0xbf, 2, 10, 0, 0)
	emit(0x07, 2, 0, 0, -168)
	emit(0xb7, 3, 0, 0, recordSize)
	emit(0xb7, 4, 0, 0, 0)
	emit(0x85, 0, 0, 0, 130)
	// Store index 0 for successful submission, 1 for a refused/full ring.
	emit(0xb7, 1, 0, 0, 0)
	emit(0x55, 0, 0, 1, 0)
	emit(0x05, 0, 0, 1, 0)
	emit(0xb7, 1, 0, 0, 1)
	emit(0x63, 10, 1, -168, 0)
	imm64(1, 1, uint64(countFD))
	emit(0xbf, 2, 10, 0, 0)
	emit(0x07, 2, 0, 0, -168)
	emit(0x85, 0, 0, 0, 1)
	emit(0x15, 0, 0, 2, 0)
	emit(0xb7, 1, 0, 0, 1)
	emit(0xdb, 0, 1, 0, 0)

	if c.ProcessGeneration {
		rawEmit(0x79, 1, 10, -8, 0)
		emit(0x57, 1, 0, 0, 2)
		jump(0x55, 1, 0, 0, "leadercounterdone")
		emit(0x62, 10, 0, -168, 9)
		imm64(1, 1, uint64(countFD))
		emit(0xbf, 2, 10, 0, 0)
		emit(0x07, 2, 0, 0, -168)
		emit(0x85, 0, 0, 0, 1)
		jump(0x15, 0, 0, 0, "leadercounterdone")
		emit(0xb7, 1, 0, 0, 1)
		emit(0xdb, 0, 1, 0, 0)
		label("leadercounterdone")
	}
	if stateRead || memory != nil {
		// Every state failure increments a separate bounded counter, even if the
		// corresponding event could not be submitted to a full ring.
		for bit := 18; bit <= 21; bit++ {
			emit(0xbf, 1, 9, 0, 0)
			emit(0x57, 1, 0, 0, 1<<bit)
			jump(0x15, 1, 0, 0, fmt.Sprintf("state%d", bit))
			emit(0x62, 10, 0, -168, int32(bit-16))
			imm64(1, 1, uint64(countFD))
			emit(0xbf, 2, 10, 0, 0)
			emit(0x07, 2, 0, 0, -168)
			emit(0x85, 0, 0, 0, 1)
			jump(0x15, 0, 0, 0, fmt.Sprintf("state%d", bit))
			emit(0xb7, 1, 0, 0, 1)
			emit(0xdb, 0, 1, 0, 0)
			label(fmt.Sprintf("state%d", bit))
		}
	}
	emit(0xbf, 1, 9, 0, 0)
	emit(0x57, 1, 0, 0, 1<<22)
	jump(0x15, 1, 0, 0, "generationcounterdone")
	emit(0x62, 10, 0, -168, 6)
	imm64(1, 1, uint64(countFD))
	emit(0xbf, 2, 10, 0, 0)
	emit(0x07, 2, 0, 0, -168)
	emit(0x85, 0, 0, 0, 1)
	jump(0x15, 0, 0, 0, "generationcounterdone")
	emit(0xb7, 1, 0, 0, 1)
	emit(0xdb, 0, 1, 0, 0)
	label("generationcounterdone")
	emit(0xbf, 1, 9, 0, 0)
	emit(0x57, 1, 0, 0, 1<<23)
	jump(0x15, 1, 0, 0, "execcounterdone")
	emit(0x62, 10, 0, -168, 7)
	imm64(1, 1, uint64(countFD))
	emit(0xbf, 2, 10, 0, 0)
	emit(0x07, 2, 0, 0, -168)
	emit(0x85, 0, 0, 0, 1)
	jump(0x15, 0, 0, 0, "execcounterdone")
	emit(0xb7, 1, 0, 0, 1)
	emit(0xdb, 0, 1, 0, 0)
	label("execcounterdone")

	emit(0xbf, 1, 9, 0, 0)
	emit(0x57, 1, 0, 0, 1<<25)
	jump(0x15, 1, 0, 0, "stackcounterdone")
	emit(0x62, 10, 0, -168, 8)
	imm64(1, 1, uint64(countFD))
	emit(0xbf, 2, 10, 0, 0)
	emit(0x07, 2, 0, 0, -168)
	emit(0x85, 0, 0, 0, 1)
	jump(0x15, 0, 0, 0, "stackcounterdone")
	emit(0xb7, 1, 0, 0, 1)
	emit(0xdb, 0, 1, 0, 0)
	label("stackcounterdone")
	label("exit")
	emit(0xb7, 0, 0, 0, 0)
	emit(0x95, 0, 0, 0, 0)
	for _, f := range fixups {
		target, ok := labels[f.label]
		if !ok {
			panic("bpfprobe: missing internal branch label: " + f.label)
		}
		offset := target - f.index - 1
		binary.LittleEndian.PutUint16(out[f.index*8+2:], uint16(int16(offset)))
	}
	return out
}
