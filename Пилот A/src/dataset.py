from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

from predict import read_stack


def read_synthetic_record(archive):
    stacks = [name for name in archive.namelist() if PurePosixPath(name).name == "stack.tif"]
    if len(stacks) != 1:
        raise ValueError("В архиве должен быть ровно один файл stack.tif.")
    stack = PurePosixPath(stacks[0])
    frames = read_stack(BytesIO(archive.read(stacks[0])))
    reference = read_stack(BytesIO(archive.read(str(stack.with_name("mask.tif"))))) > 0
    if frames.shape != reference.shape:
        raise ValueError(f"Размеры TIFF различаются: кадры {frames.shape}, маска {reference.shape}")
    return frames, reference, stack.parent


def read_sequence(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            frames, reference, _ = read_synthetic_record(archive)
        return frames, reference
    return read_stack(path), None
