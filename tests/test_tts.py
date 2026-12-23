import sys
import tempfile
import types
import unittest
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

if importlib.util.find_spec("edge_tts") is None:
    sys.modules["edge_tts"] = types.ModuleType("edge_tts")

from vocalize import main, tts


class EngineSelectionTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        patcher = patch.object(main.engine, "resolve_model", return_value=("m.pth", ""))
        patcher.start()
        self.addCleanup(patcher.stop)

    def post(self, **fields):
        return self.client.post("/tts", json={"text": "hi", "model": "m", **fields})

    def test_engine_defaults_to_edge_and_is_passed_through(self):
        with tempfile.NamedTemporaryFile(suffix=".wav") as out:
            with patch.object(tts, "synthesize", new=AsyncMock(return_value="in.mp3")) as synth, \
                    patch.object(main.engine, "convert", return_value=out.name):
                self.assertEqual(self.post(voice="en-US-AriaNeural").status_code, 200)
                self.assertEqual(synth.call_args.args[0], "edge")
                self.assertEqual(self.post(voice="af_heart", engine="kokoro").status_code, 200)
                self.assertEqual(synth.call_args.args[0], "kokoro")

    def test_bad_engine_or_voice_is_rejected(self):
        with patch.object(tts, "synthesize", new=AsyncMock()) as synth:
            for fields in (
                {"voice": "x", "engine": "nope"},
                {"voice": "jf_alpha", "engine": "kokoro"},
                {"voice": "NoSuchVoice", "engine": "system"},
            ):
                self.assertEqual(self.post(**fields).status_code, 422, fields)
            synth.assert_not_called()

    def test_only_wav_and_mp3_output_is_accepted(self):
        for export_format in ("flac", "ogg", "m4a"):
            response = self.post(voice="af_heart", export_format=export_format)
            self.assertEqual(response.status_code, 422, export_format)

    def test_system_engine_is_rejected_off_macos(self):
        with patch.object(tts.sys, "platform", "linux"):
            with self.assertRaises(tts.UnsupportedVoiceError):
                tts.resolve_voice("system", "Samantha")

    def test_bare_system_voice_name_resolves_to_the_listed_one(self):
        installed = ("Eddy (English (UK))", "Eddy (English (US))", "Daniel (English (UK))")
        with patch.object(tts.sys, "platform", "darwin"), \
                patch.object(tts, "system_voices", return_value=installed):
            self.assertEqual(tts.resolve_voice("system", "Daniel"), "Daniel (English (UK))")
            for ambiguous_or_unknown in ("Eddy", "Dan"):
                with self.assertRaises(tts.UnsupportedVoiceError):
                    tts.resolve_voice("system", ambiguous_or_unknown)

    def test_synthesis_failure_is_reported(self):
        with patch.object(tts, "synthesize", new=AsyncMock(side_effect=RuntimeError("boom"))):
            response = self.post(voice="af_heart", engine="kokoro")
        self.assertEqual(response.status_code, 500)
        self.assertIn("boom", response.json()["detail"])


@unittest.skipUnless(sys.platform == "darwin", "needs the macOS say command")
class SystemVoiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_lists_voices_and_renders_wav(self):
        voices = tts.system_voices()
        self.assertTrue(voices)
        with tempfile.TemporaryDirectory() as folder:
            # A leading dash must be spoken, not parsed as an option.
            path = await tts.synthesize(
                "system", "-v is just text", voices[0], -100, str(Path(folder) / "a")
            )
            self.assertGreater(Path(path).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
