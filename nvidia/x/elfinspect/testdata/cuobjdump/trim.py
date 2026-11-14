# trim.py out dst: keep cuobjdump -elf's header line and section table, each .nv.info section
# and each .text.<k> header with its lmem/smem line; hex-encode each cubin.
import re, sys, pathlib
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
for name in ["kernels_sm90a", "kernels_sm121a", "reqntid_sm90a", "reqntid_sm121a", "frame_sm121a"]:
    lines = (src / f"{name}.elf.txt").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.endswith("-bit ELF") or "-bit ELF:" in l)
    end = lines.index("", start)
    out, keep = lines[start:end], False
    for i, l in enumerate(lines[end:], end):
        if l and not l[0].isspace() and not l.startswith("<"):
            keep = bool(re.fullmatch(r"\.nv\.info(\.\S+)?", l))
            if re.fullmatch(r"\.text\.\S+", l):
                out += ["", l, lines[i + 1]]
                continue
            if keep:
                out.append("")
        if keep:
            out.append(l.rstrip())
    (dst / f"{name}.nvinfo.txt").write_text("\n".join(out).strip() + "\n")
    (dst / f"{name}.cubin.hex").write_text((src / f"{name}.cubin").read_bytes().hex() + "\n")
