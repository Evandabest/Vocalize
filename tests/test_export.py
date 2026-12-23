import shutil
import tempfile
import unittest
import importlib.util
from pathlib import Path

HAS_STACK = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_STACK and shutil.which("ffmpeg"), "needs the audio stack and ffmpeg")
class M4AExportTests(unittest.TestCase):
    def test_writes_m4a_and_reports_failures(self):
        import subprocess

        import numpy as np
        import soundfile as sf

        from rvc.infer.infer import VoiceConverter

        with tempfile.TemporaryDirectory() as folder:
            wav, m4a = Path(folder) / "a.wav", Path(folder) / "a.m4a"
            # 40 kHz is a common RVC model rate that AAC does not support.
            sf.write(wav, np.sin(np.arange(40000) / 20) * 0.5, 40000)
            VoiceConverter.convert_audio_format(str(wav), str(m4a), "M4A")
            self.assertEqual(m4a.read_bytes()[4:8], b"ftyp")
            with self.assertRaises(subprocess.CalledProcessError):
                VoiceConverter.convert_audio_format(
                    str(Path(folder) / "missing.wav"), str(m4a), "M4A"
                )


if __name__ == "__main__":
    unittest.main()
