"""Write a mutant of bounded.cubin: in function bounded, the deadline compare
(UISETP at 0xc0) becomes the cubin's own NOP and the back edge BRA.U !UP0 at
0xd0 becomes an unconditional BRA.U to the loop head 0x70.
Usage: mutate.py in.cubin out.cubin"""
import struct, sys

data = bytearray(open(sys.argv[1], 'rb').read())
shoff, = struct.unpack_from('<Q', data, 0x28)
shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3a)
def sh(i):
    return struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * shentsize)
strtab = sh(shstrndx)[4]
def name(off):
    return data[strtab + off:data.index(0, strtab + off)].decode()
for i in range(shnum):
    s = sh(i)
    if name(s[0]) == '.text.bounded':
        base = s[4]
        break
else:
    sys.exit('no .text.bounded')
def word(a):
    return int.from_bytes(data[base + a:base + a + 16], 'little')
def put(a, w):
    data[base + a:base + a + 16] = w.to_bytes(16, 'little')
nop, brau, selfbra = word(0x190), word(0xd0), word(0x180)
# BRA.U !UP0 and the unconditional self-branch differ in the predicate
# fields as well as the offset. Bits 10, 11 and 91 taken from the
# self-branch, found by disassembling every subset of the differing bits,
# make BRA.U with no predicate and the offset kept: an unconditional
# branch to the loop head.
bra = brau
for k in (10, 11, 91):
    bra = bra & ~(1 << k) | selfbra & (1 << k)
put(0xc0, nop)
put(0xd0, bra)
open(sys.argv[2], 'wb').write(data)
print('base %#x' % base)
