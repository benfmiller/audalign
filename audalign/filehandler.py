import fnmatch
import math
import multiprocessing
import os
import re
import subprocess
import typing
from functools import partial
from functools import wraps

import numpy as np
from pydub import AudioSegment, effects
from pydub.audio_segment import extract_wav_headers, read_wav_audio
from pydub.exceptions import CouldntDecodeError

from audalign import pcm
from audalign.config import BaseConfig
from audalign.config.fingerprint import FingerprintConfig

try:
    import noisereduce
except ImportError:
    # Optional dependency
    ...

def _import_optional_dependencies(func):
    @wraps(func)
    def wrapper_decorator(*args, **kwargs):
        try:
            import noisereduce
        except ImportError:
            raise ImportError("skimage not found, please install 'visrecognize' module")
        results = func(*args, **kwargs)
        return results

    return wrapper_decorator


def _export_format(path):
    extension = os.path.splitext(path)[1][1:]
    # FFmpeg expects a muxer name rather than a Matroska filename extension.
    if extension.lower() in ("mka", "mkv"):
        return "matroska"
    return extension


def find_files(path, extensions=["*"]):
    """
    Yields all files with given extension in path and all subdirectories

    Args
        path (str): path to folder
        extensions (list[str]): list of all extensions to include

    Yields
        p (str): file path
        extension (str): extension of file
    """

    for dirpath, dirnames, files in os.walk(path):
        for extension in extensions:
            for f in fnmatch.filter(files, "*.%s" % extension):
                p = os.path.join(dirpath, f)
                yield (p, os.path.splitext(p)[1])


# Codecs pydub decodes to pcm_s16le when ffprobe reports fltp (AudioSegment.from_file)
_FLTP_AS_S16 = ("mp3", "mp4", "aac", "webm", "ogg")
_AUDIO_STREAM = re.compile(r"Stream #\d+:\d+.*?: Audio: (\w+)[^,]*, \d+ Hz, [^,]+, (\w+)")


def _from_file(filepath: str) -> AudioSegment:
    """AudioSegment.from_file(filepath), without its ffprobe run when the decode is known.

    pydub runs ffprobe to pick the PCM codec, then ffmpeg. For the common cases the codec is
    pcm_s16le (fltp mp3/aac, 16-bit PCM), so decode straight to it, read the input stream
    from ffmpeg's own log, and keep the samples only when pydub would have chosen the same
    codec; otherwise decode again through pydub.
    """
    if filepath.lower().endswith(".wav"):
        return AudioSegment.from_file(filepath)
    command = [AudioSegment.converter, "-y", "-i", filepath, "-acodec", "pcm_s16le", "-vn", "-f", "wav", "-"]
    p = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()
    if p.returncode == 0 and len(out):
        log = err.decode(errors="ignore").split("Output #0")[0]
        streams = _AUDIO_STREAM.findall(log)
        # exactly one audio stream, and it is the one parsed (pydub decides from the first one)
        if len(streams) == 1 and log.count(": Audio: ") == 1:
            codec, sample_fmt = streams[0]
            if (codec in _FLTP_AS_S16 and sample_fmt == "fltp") or (codec == "pcm_s16le" and sample_fmt == "s16"):
                segment = _segment_from_wav_pipe(out)
                if segment is not None:
                    return segment
    del out
    return AudioSegment.from_file(filepath)


def _segment_from_wav_pipe(out: bytes):
    """AudioSegment(bytes(fix_wav_headers(bytearray(out)))), as pydub builds it, with one copy
    of the samples instead of three.

    fix_wav_headers only rewrites the RIFF size and the data chunk size so that the data chunk
    runs to the end of the output; the format chunk is untouched. So the format comes from the
    header and the samples are everything after the data chunk header. Returns None when the
    output is not plain 16-bit WAV, and the caller falls back to pydub.
    """
    headers = extract_wav_headers(out)
    if not headers or headers[-1].id != b"data":
        return None
    if len(out) > 2**32:
        raise CouldntDecodeError("Unable to process >4GB files")
    data_start = headers[-1].position + 8
    wav = read_wav_audio(out[:data_start])  # format fields only; raises like pydub on a bad format
    if wav.bits_per_sample != 16:
        return None
    return AudioSegment(
        data=out[data_start:],
        metadata={
            "channels": wav.channels,
            "sample_width": 2,
            "frame_rate": wav.sample_rate,
            "frame_width": wav.channels * 2,
        },
    )


def _to_mono_16bit(audiofile: AudioSegment, sample_rate, normalize) -> AudioSegment:
    """set_frame_rate, set_sample_width(2), set_channels(1) and effects.normalize, as pydub
    does them, with the audioop work done by audalign.pcm in numpy for 16-bit mono/stereo."""
    if (
        audiofile.sample_width != 2
        or audiofile.channels not in (1, 2)
        or len(audiofile._data) % audiofile.frame_width
    ):
        audiofile = audiofile.set_frame_rate(sample_rate)
        audiofile = audiofile.set_sample_width(2)
        audiofile = audiofile.set_channels(1)
        if normalize:
            audiofile = effects.normalize(audiofile)
        return audiofile
    frames = np.frombuffer(audiofile._data, np.int16).reshape(-1, audiofile.channels)
    if audiofile.frame_rate != sample_rate and len(frames):
        frames = pcm.ratecv(frames, audiofile.frame_rate, sample_rate)
    samples = pcm.tomono(frames) if audiofile.channels == 2 else frames[:, 0]
    if normalize:
        samples = pcm.normalize(samples)
    return audiofile._spawn(
        data=samples.tobytes(),
        overrides={"frame_rate": sample_rate, "channels": 1, "frame_width": 2},
    )


def create_audiosegment(
    filepath: str,
    start_end: tuple = None,
    sample_rate=BaseConfig.sample_rate,
    length=None,
    unprocessed=False,
    normalize=BaseConfig.normalize,
) -> AudioSegment:
    if sample_rate is None:
        sample_rate = BaseConfig.sample_rate
    if os.path.splitext(filepath)[1] in [".txt", ".json"]:
        raise CouldntDecodeError
    if len(filepath) > 0:
        audiofile = _from_file(filepath)
    else:
        if length is None:
            audiofile = AudioSegment.silent(duration=0, frame_rate=sample_rate)
        else:
            audiofile = AudioSegment.silent(duration=length, frame_rate=sample_rate)
    if not unprocessed:
        audiofile = _to_mono_16bit(audiofile, sample_rate, normalize)
    else:
        sample_rate = audiofile.frame_rate
    if start_end is not None:

        # Does the preprocessing and bounds checking
        start_end = list(start_end)
        start_end = [start_end[0] * 1000, start_end[1] * 1000]
        if start_end[1] > 0 and start_end[1] < start_end[0]:
            raise ValueError  # if end is greater than 0, end must be greater than start
        if start_end[0] < 0:
            raise ValueError  # Start must be >= 0
        if start_end[0] > len(audiofile):
            start_end[0] = len(audiofile)
        if start_end[1] > len(audiofile):
            start_end[1] = len(audiofile)
        if start_end[1] * -1 > len(audiofile):
            start_end[1] = len(audiofile) * -1

        # Does the silencing for start
        start_silence = AudioSegment.silent(
            duration=(start_end[0]), frame_rate=sample_rate
        )
        audiofile = start_silence + audiofile[start_end[0] :]

        # Does the silencing for end
        if start_end[1] > 0:
            end_silence = AudioSegment.silent(
                duration=len(audiofile) - (start_end[1]), frame_rate=sample_rate
            )
            audiofile = audiofile[: start_end[1]] + end_silence
        elif start_end[1] < 0:
            end_silence = AudioSegment.silent(
                duration=(start_end[1]) * -1, frame_rate=sample_rate
            )
            start_end[1] += len(audiofile)
            audiofile = audiofile[: start_end[1]] + end_silence

    return audiofile


def get_audio_files_directory(directory_path: str, full_path: bool = False,
        can_read_extensions: list[str] = BaseConfig.can_read_extensions,
        cant_read_extensions: list[str] = BaseConfig.cant_read_extensions,

                              ) -> list:
    """returns a list of the file paths in directory that are audio

    Args:
        directory_path (str): string of filepath

    Returns:
        list: of all paths in file that are audio
    """
    aud_list = []
    for file_path, ext in find_files(directory_path):
        if check_is_audio_file(file_path=file_path, can_read_extensions=can_read_extensions, cant_read_extensions=cant_read_extensions):
            if full_path is False:
                aud_list += [os.path.basename(file_path)]
            else:
                aud_list += [file_path]
    return aud_list


def check_is_audio_file(
        file_path: str,
        can_read_extensions: list[str] = BaseConfig.can_read_extensions,
        cant_read_extensions: list[str] = BaseConfig.cant_read_extensions,
        ) -> bool:
    ext = os.path.splitext(file_path)[1]
    try:
        if ext in [".txt", ".json"] or ext in cant_read_extensions:
            return False
        elif ext.lower() not in can_read_extensions:
            AudioSegment.from_file(file_path)
    except CouldntDecodeError:
        return False
    return True


def read(
    filename: str,
    wrdestination=None,
    start_end: tuple = None,
    sample_rate=BaseConfig.sample_rate,
    normalize: bool = BaseConfig.normalize,
    cant_read_extensions: list[str] = BaseConfig.cant_read_extensions,
):
    """
    Reads any file supported by pydub (ffmpeg) and returns a numpy array and the bit depth

    Args
        filename (str): path to audio file
        wrdestination (str): writes the audio file after processing

    Returns
    -------
        channel (array[int]): array of audio data
        frame_rate (int): returns the bit depth
    """

    if os.path.splitext(filename)[1] in cant_read_extensions:
        raise CouldntDecodeError
    audiofile = create_audiosegment(
        filename, start_end=start_end, sample_rate=sample_rate, normalize=normalize
    )
    data = np.frombuffer(audiofile._data, np.int16)
    if wrdestination:
        with open(wrdestination, "wb") as file_place:
            audiofile.export(file_place, format=_export_format(wrdestination))
    return data, audiofile.frame_rate


def _floatify_data(audio_segment: AudioSegment):
    data = np.frombuffer(audio_segment._data, np.int16).astype(np.float32)
    data[np.where(data < 0)] /= 32768
    data[np.where(data > 0)] /= 32767
    return data


def _int16ify_data(data: np.ndarray):
    data[np.where(data < 0)] *= 32768
    data[np.where(data > 0)] *= 32767
    return data.astype(np.int16)


@_import_optional_dependencies
def noise_remove(
    filepath,
    noise_start,
    noise_end,
    destination,
    write_extension: str = None,
    alt_noise_filepath=None,
    prop_decrease=1,
    config: BaseConfig = FingerprintConfig(),
    **kwargs,
):
    audiofile = create_audiosegment(filepath)
    new_data = _floatify_data(audiofile)

    if not alt_noise_filepath:
        noisy_part = new_data[
            (noise_start * BaseConfig.sample_rate) : (
                noise_end * BaseConfig.sample_rate
            )
        ]
    else:
        noise_audiofile = create_audiosegment(alt_noise_filepath)
        noise_new_data = _floatify_data(noise_audiofile)
        noisy_part = noise_new_data[
            (noise_start * BaseConfig.sample_rate) : (
                noise_end * BaseConfig.sample_rate
            )
        ]

    print(f"Reducing noise: {filepath}")
    reduced_noise_data = noisereduce.reduce_noise(
        y=new_data,
        sr=BaseConfig.sample_rate,
        y_noise=noisy_part,
        prop_decrease=prop_decrease,
        **kwargs,
    )

    audiofile._data = _int16ify_data(reduced_noise_data)
    # if you pass in a folder for destination
    if len(os.path.splitext(destination)[1]) == 0:
        destination = os.path.join(destination, os.path.basename(filepath))
    if write_extension is not None:
        if write_extension[0] != ".":
            write_extension = "." + write_extension
        destination_name = os.path.splitext(destination)[0] + write_extension
        print(f"Writing {destination_name}")
        with open(destination_name, "wb") as file_place:
            audiofile.export(
                file_place, format=_export_format(destination_name)
            )
    else:
        print(f"Writing {destination}")
        with open(destination, "wb") as file_place:
            audiofile.export(file_place, format=_export_format(destination))


def noise_remove_directory(
    directory,
    noise_filepath,
    noise_start,
    noise_end,
    destination_directory,
    write_extension: str = None,
    prop_decrease=1,
    use_multiprocessing=False,
    num_processes=None,
    config: BaseConfig = FingerprintConfig(),
    **kwargs,
):
    noise_data = _floatify_data(create_audiosegment(noise_filepath))[
        (noise_start * BaseConfig.sample_rate) : (noise_end * BaseConfig.sample_rate)
    ]
    file_names = []
    for file_path, _ in find_files(directory):
        file_names += [file_path]

    _reduce_noise = partial(
        _remove_noise,
        noise_section=noise_data,
        destination_directory=destination_directory,
        prop_decrease=prop_decrease,
        write_extension=write_extension,
        base_config=config,
        **kwargs,
    )

    if use_multiprocessing == True:

        try:
            nprocesses = num_processes or multiprocessing.cpu_count()
        except NotImplementedError:
            nprocesses = 1
        else:
            nprocesses = 1 if nprocesses <= 0 else nprocesses

        with multiprocessing.Pool(nprocesses) as pool:

            pool.map(_reduce_noise, file_names)

            pool.close()
            pool.join()
    else:
        for i in file_names:
            _reduce_noise(i)


@_import_optional_dependencies
def _remove_noise(
    file_path,
    noise_section=[],
    write_extension: str = None,
    destination_directory="",
    prop_decrease=1,
    base_config: BaseConfig = FingerprintConfig(),
    **kwargs,
):

    try:
        print(f"Reducing noise: {file_path}")
        audiofile = create_audiosegment(file_path)
        new_data = _floatify_data(audiofile)

        reduced_noise_data = noisereduce.reduce_noise(
            y=new_data,
            sr=BaseConfig.sample_rate,
            y_noise=noise_section,
            prop_decrease=prop_decrease,
            **kwargs,
        )

        audiofile._data = _int16ify_data(reduced_noise_data)

        file_name = os.path.basename(file_path)
        destination_name = os.path.join(destination_directory, file_name)
        if os.path.splitext(destination_name)[1].lower() in base_config.cant_write_extensions:
            destination_name = os.path.splitext(destination_name)[0] + ".wav"

        if write_extension is not None:
            if write_extension[0] != ".":
                write_extension = "." + write_extension
            destination_name = os.path.splitext(destination_name)[0] + write_extension
            print(f'Noise reduced for "{file_path}" writing to "{destination_name}"')
            with open(destination_name, "wb") as file_place:
                audiofile.export(
                    file_place, format=_export_format(destination_name)
                )
        else:
            print(f'Noise reduced for "{file_path}" writing to "{destination_name}"')
            with open(destination_name, "wb") as file_place:
                audiofile.export(
                    file_place, format=_export_format(destination_name)
                )

    except CouldntDecodeError:
        print(f"    Coudn't Decode {file_path}")


def calc_array_indexes(array_length, width, overlap_ratio):
    index_list = []
    if width > array_length:
        index_list += [0]
    else:
        [
            index_list.append(i)
            for i in range(
                0, array_length - int(width), int(width * (1 - overlap_ratio))
            )
        ]
        if (
            array_length - int(width) not in index_list
            and array_length - int(width) > 0
        ):
            index_list.append(array_length - int(width))
    return index_list


def calc_overlap_array(length, index_list, width):
    overlap_array = np.zeros(length, dtype=np.float32)
    for index in index_list:
        overlap_array[index : index + width] += 1
    return overlap_array


def uniform_level_directory(
    directory: str,
    destination: str,
    write_extension: str = None,
    mode: str = "normalize",
    width: float = 5,
    overlap_ratio=0.5,
    exclude_min_db=-70,
    use_multiprocessing=False,
    num_processes=None,
    config: BaseConfig = FingerprintConfig(),
):
    _uniform_level_ = partial(
        _uniform_level,
        destination_name=destination,
        write_extension=write_extension,
        mode=mode,
        width=width,
        overlap_ratio=overlap_ratio,
        exclude_min_db=exclude_min_db,
        base_config=config,
    )

    if use_multiprocessing == True:

        try:
            nprocesses = num_processes or multiprocessing.cpu_count()
        except NotImplementedError:
            nprocesses = 1
        else:
            nprocesses = 1 if nprocesses <= 0 else nprocesses

        with multiprocessing.Pool(nprocesses) as pool:

            pool.map(_uniform_level_, (x[0] for x in find_files(directory)))

            pool.close()
            pool.join()
    else:
        for i in (x[0] for x in find_files(directory)):
            _uniform_level_(i)


def _uniform_level(
    file_path: str,
    destination_name: str,
    write_extension: str = None,
    mode: str = "normalize",
    width: float = 5,
    overlap_ratio=0.5,
    exclude_min_db=-70,
    base_config: BaseConfig = FingerprintConfig(),
):
    assert overlap_ratio < 1 and overlap_ratio >= 0
    try:
        print(f"Uniform Leveling: {file_path}")
        audiofile = create_audiosegment(file_path)
        audiofile_data = np.frombuffer(audiofile._data, np.int16)
        width *= BaseConfig.sample_rate
        if width > len(audiofile_data):
            width = len(audiofile_data)
        index_list = calc_array_indexes(
            len(audiofile_data),
            width,
            overlap_ratio,
        )
        overlap_array = calc_overlap_array(len(audiofile_data), index_list, width)
        if mode == "normalize":
            audiofile._data = level_by_normalize(
                audiofile_data,
                index_list,
                overlap_array,
                width,
                exclude_min_db,
            ).astype(np.int16)
        elif mode == "average":
            audiofile._data = level_by_ave(
                audiofile_data,
                index_list,
                overlap_array,
                width,
                exclude_min_db,
            ).astype(np.int16)
        else:
            raise ValueError(
                f'Mode must be either "normalize" or "average", not {mode}'
            )
        audiofile = effects.normalize(audiofile)

        file_name = os.path.basename(file_path)
        if len(os.path.splitext(destination_name)[1]) == 0:
            destination_name = os.path.join(destination_name, file_name)
        if os.path.splitext(destination_name)[1].lower() in base_config.cant_write_extensions:
            destination_name = os.path.splitext(destination_name)[0] + ".wav"

        if write_extension is not None:
            if write_extension[0] != ".":
                write_extension = "." + write_extension
            destination_name = os.path.splitext(destination_name)[0] + write_extension
            print(f'Uniform leveled "{file_path}" writing to "{destination_name}"')
            with open(destination_name, "wb") as file_place:
                audiofile.export(
                    file_place, format=_export_format(destination_name)
                )
        else:
            print(f'Uniform leveled "{file_path}" writing to "{destination_name}"')
            with open(destination_name, "wb") as file_place:
                audiofile.export(
                    file_place, format=_export_format(destination_name)
                )
    except CouldntDecodeError:
        print(f"    Coudn't Decode {file_path}")


def level_by_normalize(
    audiofile_data, index_list, overlap_array, width, exclude_min_db
):
    new_audio_data = np.zeros(len(audiofile_data), dtype=np.float32)
    silent_audiosegment = create_audiosegment(
        "", length=width / BaseConfig.sample_rate * 1000
    )
    for index in index_list:
        silent_audiosegment._data = audiofile_data[index : index + width]
        if silent_audiosegment.max_dBFS < exclude_min_db:
            continue
        silent_audiosegment = effects.normalize(silent_audiosegment)
        new_audio_data[index : index + width] += np.frombuffer(
            silent_audiosegment._data, dtype=np.int16
        )
    new_audio_data /= overlap_array
    return new_audio_data


def level_by_ave(audiofile_data, index_list, overlap_array, width, exclude_min_db):
    new_audio_data = np.zeros(len(audiofile_data), dtype=np.float32)
    audiosegment_slicer = create_audiosegment(
        "", length=width / BaseConfig.sample_rate * 1000
    )
    average_level_list = []

    for index in index_list:
        audiosegment_slicer._data = audiofile_data[index : index + width]
        if audiosegment_slicer.max_dBFS < exclude_min_db:
            continue
        average_level_list.append(
            (index, audiosegment_slicer.dBFS, audiosegment_slicer.max_dBFS)
        )
    target_ave = max(average_level_list, key=lambda x: x[2] - x[1])
    target_ave = target_ave[2] - target_ave[1]
    for index, ave_db, _ in average_level_list:
        audiosegment_slicer._data = audiofile_data[index : index + width]
        audiosegment_slicer = audiosegment_slicer + (-ave_db - target_ave)
        new_audio_data[index : index + width] += np.frombuffer(
            audiosegment_slicer._data, dtype=np.int16
        )
    new_audio_data /= overlap_array
    return new_audio_data


def shift_get_files(
    results: dict, sample_rate: int = None, normalize: bool = BaseConfig.normalize
):
    names_and_paths = results.pop("names_and_paths")
    temp_a = results.pop("match_info")
    temp_rankings = None
    if results.get("rankings") is not None:
        temp_rankings = results.pop("rankings")

    shifts_files = _shift_files(
        results,
        None,
        names_and_paths,
        None,
        sample_rate=sample_rate,
        return_files=True,
        normalize=normalize,
    )
    results["names_and_paths"] = names_and_paths
    results["match_info"] = temp_a
    if temp_rankings is not None:
        results["rankings"] = temp_rankings
    return shifts_files


def shift_write_files(
    files_shifts: dict,
    destination_path: str,
    names_and_paths: dict,
    write_extension: str,
    write_multi_channel: bool = False,
    unprocessed: bool = False,
    normalize: bool = BaseConfig.normalize,
):
    """
    Args
    ----
        files_shifts (dict{float}): dict with file path as key and shift as value
        destination_path (str): folder to write file to
        names_and_paths (dict{str}): dict with name as key and path as value
        write_extension (str): if given, writes all alignments with given extension (ex. ".wav" or "wav")
        write_multi_channel (bool): If true, only write out combined file with each input audio file being one channel. If false, write out shifted files separately and total combined file
        unprocessed (bool): If true, writes files without processing
        normalize (bool): if true, normalizes file when read
    """
    _shift_files(
        files_shifts,
        destination_path,
        names_and_paths,
        write_extension,
        write_multi_channel=write_multi_channel,
        return_files=False,
        unprocessed=unprocessed,
        normalize=normalize,
    )


def _shift_files(
    files_shifts: dict,
    destination_path: typing.Optional[str],
    names_and_paths: dict,
    write_extension: typing.Optional[str],
    write_multi_channel: bool = False,
    sample_rate: int = None,
    return_files: bool = False,
    unprocessed: bool = False,
    normalize: bool = BaseConfig.normalize,
):
    if sample_rate is None:
        sample_rate = BaseConfig.sample_rate

    if write_extension:
        if write_extension[0] != ".":
            write_extension = "." + write_extension

    if not write_multi_channel:
        return _shift_write_separate(
            files_shifts,
            destination_path,
            names_and_paths,
            write_extension,
            sample_rate=sample_rate,
            return_files=return_files,
            unprocessed=unprocessed,
            normalize=normalize,
        )
    else:
        return _shift_write_multichannel(
            files_shifts,
            destination_path,
            names_and_paths,
            write_extension,
            sample_rate=sample_rate,
            return_files=return_files,
            unprocessed=unprocessed,
            normalize=normalize,
        )


def _shift_write_separate(
    files_shifts: dict,
    destination_path: typing.Optional[str],
    names_and_paths: dict,
    write_extension: typing.Optional[str],
    sample_rate: int = None,
    return_files: bool = False,
    unprocessed: bool = False,
    normalize: bool = BaseConfig.normalize,
    base_config: BaseConfig = FingerprintConfig(),
):
    audsegs = _shift_prepend_space_audsegs(
        files_shifts=files_shifts,
        names_and_paths=names_and_paths,
        sample_rate=sample_rate,
        return_files=return_files,
        unprocessed=unprocessed,
        normalize=normalize,
    )
    if return_files:
        return audsegs
    for file_path, audseg in audsegs.items():
        _write_single_shift(
            audiofile=audseg,
            file_path=file_path,
            destination_path=destination_path,
            write_extension=write_extension,
            base_config=base_config,
        )

    audsegs = list(audsegs.values())

    if unprocessed:
        # Still have to guarantee they'll combine for total file
        # No normalization
        for i, audseg in enumerate(audsegs):
            audseg = audseg.set_frame_rate(sample_rate)
            audseg = audseg.set_sample_width(2)
            audseg = audseg.set_channels(1)
            audsegs[i] = audseg

    # adds silence to end of tracks to make them equally long for total
    longest_bytes = max(len(audseg._data) for audseg in audsegs)
    for i in range(len(audsegs)):
        data = audsegs[i]._data
        len_difference = longest_bytes - len(data)
        if len_difference > 0:
            new_zeros = bytearray(len_difference)
            audsegs[i]._data = data + new_zeros

    # lower volume so the sum is the same volume
    total_files = audsegs[0] - (3 * math.log(len(files_shifts), 2))

    for i in audsegs[1:]:
        total_files = total_files.overlay(i - (3 * math.log(len(files_shifts), 2)))

    total_files = effects.normalize(total_files)

    if write_extension:
        total_name = os.path.join(destination_path, "total") + write_extension
        print(f"Writing {total_name}")
        with open(total_name, "wb") as file_place:
            total_files.export(file_place, format=_export_format(total_name))

    else:

        total_name = os.path.join(destination_path, "total.wav")

        print(f"Writing {total_name}")

        with open(total_name, "wb") as file_place:
            total_files.export(file_place, format=_export_format(total_name))


def _shift_prepend_space_audsegs(
    files_shifts: dict,
    names_and_paths: dict,
    sample_rate: int,
    return_files: bool = False,
    unprocessed: bool = False,
    normalize: bool = BaseConfig.normalize,
):
    audsegs = {}
    for name in files_shifts.keys():
        file_path = names_and_paths[name]
        if return_files:
            audsegs[file_path] = files_shifts[name]
        else:
            audiofile = create_audiosegment(
                file_path,
                sample_rate=sample_rate,
                unprocessed=unprocessed,
                normalize=normalize,
            )
            if unprocessed:
                sample_rate = audiofile.frame_rate
            silence = AudioSegment.silent(
                (files_shifts[name]) * 1000, frame_rate=sample_rate
            )
            audiofile: AudioSegment = silence + audiofile
            audsegs[file_path] = audiofile
    return audsegs


def _write_single_shift(
    audiofile: AudioSegment,
    file_path: str,
    destination_path: str,
    write_extension: str,
    base_config: BaseConfig = FingerprintConfig(),
):

    file_name = os.path.basename(file_path)
    destination_name = os.path.join(destination_path, file_name)  # type: ignore

    if os.path.splitext(destination_name)[1] in base_config.cant_write_extensions:
        destination_name = os.path.splitext(destination_name)[0] + ".wav"

    os.makedirs(os.path.dirname(destination_name), exist_ok=True)

    if write_extension:
        destination_name = os.path.splitext(destination_name)[0] + write_extension

        print(f"Writing {destination_name}")

        with open(destination_name, "wb") as file_place:
            audiofile.export(
                file_place, format=_export_format(destination_name)
            )

    else:
        print(f"Writing {destination_name}")

        with open(destination_name, "wb") as file_place:
            audiofile.export(
                file_place, format=_export_format(destination_name)
            )


def _shift_write_multichannel(
    files_shifts: dict,
    destination_path: typing.Optional[str],
    names_and_paths: dict,
    write_extension: typing.Optional[str],
    sample_rate: int,
    return_files: bool = False,
    unprocessed: bool = False,
    normalize: bool = BaseConfig.normalize,
):
    audsegs = _shift_prepend_space_audsegs(
        files_shifts=files_shifts,
        names_and_paths=names_and_paths,
        sample_rate=sample_rate,
        return_files=return_files,
        unprocessed=unprocessed,
        normalize=normalize,
    )
    if return_files:
        return audsegs
    if unprocessed:
        # Still have to guarantee they'll combine for total file
        # No normalization
        for file_name, audseg in audsegs.items():
            audseg = audseg.set_frame_rate(sample_rate)
            audseg = audseg.set_sample_width(2)
            audseg = audseg.set_channels(1)
            audsegs[file_name] = audseg
    # sorts channels by filename
    audsegs = [x[1] for x in sorted(list(audsegs.items()))]
    # adds silence to end of tracks to make them equally long for total
    longest_bytes = max(len(audseg._data) for audseg in audsegs)
    for i in range(len(audsegs)):
        data = audsegs[i]._data
        len_difference = longest_bytes - len(data)
        if len_difference > 0:
            new_zeros = bytearray(len_difference)
            audsegs[i]._data = data + new_zeros
    total_files = AudioSegment.from_mono_audiosegments(*audsegs)
    total_files = effects.normalize(total_files)

    if write_extension:
        total_name = os.path.join(destination_path, "multi_channel_total") + write_extension  # type: ignore
        print(f"Writing {total_name}")
        with open(total_name, "wb") as file_place:
            total_files.export(file_place, format=_export_format(total_name))
    else:
        total_name = os.path.join(destination_path, "multi_channel_total.wav")  # type: ignore
        print(f"Writing {total_name}")
        with open(total_name, "wb") as file_place:
            total_files.export(file_place, format=_export_format(total_name))


def shift_write_file(
    file_path,
    destination_path,
    offset_seconds,
    unprocessed: bool = False,
    normalize: bool = BaseConfig.normalize,
):
    audiofile = create_audiosegment(
        file_path, unprocessed=unprocessed, normalize=normalize
    )
    sample_rate: int = audiofile.frame_rate
    silence = AudioSegment.silent(offset_seconds * 1000, frame_rate=sample_rate)
    audiofile = silence + audiofile
    with open(destination_path, "wb") as file_place:
        audiofile.export(file_place, format=_export_format(destination_path))


def get_shifted_file(
    file_path,
    offset_seconds,
    sample_rate=BaseConfig.sample_rate,
    normalize: bool = BaseConfig.normalize,
) -> np.array:
    silence = AudioSegment.silent(offset_seconds * 1000, frame_rate=sample_rate)

    audiofile = create_audiosegment(
        file_path, sample_rate=sample_rate, normalize=normalize
    )
    audiofile = silence + audiofile
    return np.frombuffer(audiofile._data, np.int16)
