"""Speaks lines one after another with Windows' own voice: free and offline.

One hidden PowerShell keeps the voice loaded, so a line starts at once. A serious line
drops what is waiting and cuts off what is being said.
"""
from __future__ import annotations

import base64
import subprocess

_SCRIPT = """
$v = New-Object -ComObject SAPI.SpVoice
foreach ($want in 'Catherine','James') {
  foreach ($t in $v.GetVoices()) { if ($t.GetDescription() -match $want) { $v.Voice = $t; $want = $null; break } }
  if (-not $want) { break }
}
$v.Rate = 1
while (($line = [Console]::In.ReadLine()) -ne $null) {
  $flags = 1; if ($line[0] -eq '!') { $flags = 3 }
  $v.Speak([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($line.Substring(1))), $flags) | Out-Null
}
"""


class Voice:
    def __init__(self) -> None:
        self.on = True
        self._process: subprocess.Popen | None = None

    def _start(self) -> subprocess.Popen:
        script = base64.b64encode(_SCRIPT.encode("utf-16-le")).decode()
        return subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", script],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    def say(self, text: str, urgent: bool = False) -> None:
        if not self.on:
            return
        try:
            if self._process is None or self._process.poll() is not None:
                self._process = self._start()
            line = ("!" if urgent else ".") + base64.b64encode(text.encode()).decode() + "\n"
            self._process.stdin.write(line.encode())
            self._process.stdin.flush()
        except OSError:
            self._process = None  # The text is in the window too.

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()  # Our own process: silence at once.
            self._process = None
