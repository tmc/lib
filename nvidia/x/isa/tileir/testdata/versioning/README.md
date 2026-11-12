# CUDA Tile IR legacy bytecode fixtures

Three bytecode files written by NVIDIA's released toolchains, from the
CUDA Tile IR project, as hexadecimal text (xxd -p -c 32):

	repository: github.com/NVIDIA/cuda-tile
	commit:     25732e3308abd43c0aa9007a7b3b012598bbcf15 (v13.5.0)
	path:       test/Bytecode/versioning/Inputs/13.2 and 13.3
	license:    Apache License 2.0 with LLVM Exceptions (see the repository)

The tests beside them in that repository (partition_view_optional_enum_
legacy_valid_backward_compat.mlir, i1_splat_legacy_backward_compat.mlir,
i1_non_splat_legacy_backward_compat.mlir) say what each file holds and
that the 13.2 and 13.3 releases wrote them. TestLegacyFixtures decodes
each to a Module and encodes that at the file's version, requiring the
same bytes.

What they cover: the presence byte of a partition view's padding value
before 13.3, and i1 constants before 13.4. Nothing here holds an
operation whose flags or attributes are newer than the file.
