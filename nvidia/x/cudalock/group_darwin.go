package cudalock

// groupAlive reports whether process group pgid has any member.
func groupAlive(pgid int) bool {
	return killGroupAlive(pgid)
}
