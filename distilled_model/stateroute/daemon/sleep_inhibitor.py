"""macOS Sleep Inhibitor: Prevents idle, system, and disk sleep via caffeinate."""

import os
import signal
import subprocess
import sys
from typing import Optional


class MacOSSleepInhibitor:
    """
    Context manager that launches macOS caffeinate to keep the system awake
    during long-running distillation and training jobs.
    """

    def __init__(self, description: str = "StateRoute Distillation"):
        self.description = description
        self.process: Optional[subprocess.Popen] = None
        self.is_macos = sys.platform == "darwin"

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def start(self):
        """Starts caffeinate background process."""
        if not self.is_macos:
            print("[SleepInhibitor] Non-macOS environment detected; caffeinate disabled.")
            return

        try:
            # -d: prevent display sleep
            # -i: prevent idle sleep
            # -m: prevent disk idle sleep
            # -s: prevent system sleep when plugged in
            # -u: declare user activity
            cmd = ["caffeinate", "-dimsu"]
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=os.setpgrp,
            )
            print(f"[SleepInhibitor] Activated caffeinate (PID: {self.process.pid}) for {self.description}")
        except Exception as e:
            print(f"[SleepInhibitor] Failed to launch caffeinate: {e}")

    def stop(self):
        """Terminates caffeinate cleanly."""
        if self.process is not None:
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                self.process.wait(timeout=2)
                print("[SleepInhibitor] Deactivated caffeinate.")
            except Exception:
                pass
            finally:
                self.process = None
