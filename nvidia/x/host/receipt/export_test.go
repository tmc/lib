package receipt

// NoteKey returns what rep.StatusNote says without its numbers, as the
// Lean model's Note renders it: for the differential tie.
func NoteKey(rep *VerifyReport) string { return rep.noteKey.String() }
