"""Test-run setup.

- Keep tests away from the user's real library (the EffectsEngine folder in
  APPDATA): saved palettes and gradients go to a throwaway folder.
- Opt out of Windows power throttling, so the speed checks measure the code
  and not whether the shell that started pytest is in front."""
import os
import tempfile

from ui.winperf import disable_power_throttling

os.environ["EFFECTS_ENGINE_HOME"] = tempfile.mkdtemp(prefix="e2_test_home_")
disable_power_throttling()
