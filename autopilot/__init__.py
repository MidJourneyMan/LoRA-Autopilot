"""LoRA Autopilot: the hands of the agent. Every command prints one JSON object."""

import os as _os
import subprocess as _subprocess

__version__ = "0.1.0"

if _os.name == "nt":
    # Background jobs have no visible console. Any program they start (nvidia-smi, python, the
    # trainer) would otherwise open an empty console window on the user's screen. Default every
    # child process to a hidden console unless the caller chose its own console flags.
    _CONSOLE_FLAGS = (_subprocess.CREATE_NO_WINDOW | _subprocess.DETACHED_PROCESS
                      | _subprocess.CREATE_NEW_CONSOLE)
    _orig_init = _subprocess.Popen.__init__

    def _quiet_init(self, *args, **kwargs):
        flags = kwargs.get("creationflags", 0) or 0
        if not flags & _CONSOLE_FLAGS:
            kwargs["creationflags"] = flags | _subprocess.CREATE_NO_WINDOW
        _orig_init(self, *args, **kwargs)

    if not getattr(_subprocess.Popen, "_autopilot_quiet", False):
        _subprocess.Popen.__init__ = _quiet_init
        _subprocess.Popen._autopilot_quiet = True
