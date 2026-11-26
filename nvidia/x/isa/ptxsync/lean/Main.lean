import PTXSync

open PTXSync

def parseStep (arg : String) : Step :=
  if arg == "step" then .localStep
  else match arg.toNat? with
    | some id => .barrier id
    | none => .unsupported

def main (args : List String) : IO Unit :=
  match check (args.map parseStep) with
  | some arrivals => IO.println ("CHECKED " ++ String.intercalate " " (arrivals.map toString))
  | none => IO.println "UNKNOWN"
