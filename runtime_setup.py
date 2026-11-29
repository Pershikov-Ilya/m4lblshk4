"""Local runtime configuration shared by GUI entry points."""
import os
import sys
from pathlib import Path

# Relative paths avoid Tcl startup failures with Cyrillic Windows paths.
local_tcl = Path(sys.prefix) / "tcl"
if os.name == "nt" and (local_tcl / "tcl8.6" / "init.tcl").is_file():
    os.environ["TCL_LIBRARY"] = Path(os.path.relpath(local_tcl / "tcl8.6")).as_posix()
    os.environ["TK_LIBRARY"] = Path(os.path.relpath(local_tcl / "tk8.6")).as_posix()

