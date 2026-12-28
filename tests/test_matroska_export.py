import shutil

import pytest
from pydub import AudioSegment

from audalign import write_shifted_file


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
@pytest.mark.parametrize("extension", ["mka", "MKA", "mkv", "wav"])
def test_write_shifted_file_selects_muxer(tmp_path, extension):
    source = tmp_path / "source.wav"
    output = tmp_path / f"shifted.{extension}"
    silence = AudioSegment.silent(duration=500, frame_rate=44100)
    silence.export(str(source), format="wav").close()

    write_shifted_file(str(source), str(output), 0.25)

    header = output.read_bytes()[:4]
    assert header == (b"RIFF" if extension == "wav" else b"\x1aE\xdf\xa3")
