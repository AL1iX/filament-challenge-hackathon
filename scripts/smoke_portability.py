"""Verify the standalone commands with a miniature dataset beside a clean copy."""
from pathlib import Path
import os
from shutil import copyfile, copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import tifffile


def main():
    repository = Path(__file__).resolve().parents[1]
    pilot = repository / "Пилот A"
    environment = {**os.environ, "PYTHONUTF8": "1"}
    environment.pop("FILAMENT_DATA_DIR", None)

    with TemporaryDirectory(prefix="filament-smoke-") as directory:
        workspace = Path(directory)
        clone = workspace / "Клон проекта" / "Пилот A"
        copytree(pilot / "src", clone / "src")
        for checkpoint in ("unet.pt", "seed-20261216/unet.pt", "seed-20261217/unet.pt"):
            relative = Path("результаты") / "unet" / checkpoint
            destination = clone / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            copyfile(pilot / relative, destination)
        data = workspace / "Датасеты"
        real = data / "real-motility-assay" / "motility_assay_sequence_01.tif"
        real.parent.mkdir(parents=True)
        synthetic = data / "filament-synth-0.1" / "S0001.zip"
        synthetic.parent.mkdir()
        frames = np.full((2, 33, 35), 500, dtype=np.uint16)
        frames[0, 7:25, 16] = 1000
        frames[1, 7:25, 17] = 1000
        reference = (frames > 500).astype(np.uint8)
        mask_file = workspace / "эталон.tif"
        tifffile.imwrite(real, frames, photometric="minisblack", metadata={"axes": "TYX"})
        tifffile.imwrite(mask_file, reference, photometric="minisblack", metadata={"axes": "TYX"})
        with zipfile.ZipFile(synthetic, "w") as archive:
            archive.write(real, "S0001/stack.tif")
            archive.write(mask_file, "S0001/mask.tif")

        def run(*arguments):
            subprocess.run([sys.executable, "-B", *map(str, arguments)], cwd=clone,
                           env=environment, check=True)

        run("-c", "import tkinter; print('Tcl', tkinter.Tcl().eval('info patchlevel'))")
        run("src/viewer.py", "--check")
        run("src/viewer.py", "--input", synthetic, "--check")
        for method, script, extra in (
            ("classical", "predict.py", ()),
            ("unet", "predict_unet.py", ("--device", "cpu")),
            ("committee", "predict_unet.py", ("--committee", "--device", "cpu")),
        ):
            output = clone / "прогоны" / f"маска {method}.tif"
            run(f"src/{script}", "--input", real, "--output", output, *extra)
            mask = tifffile.imread(output)
            assert mask.shape == frames.shape, mask.shape
            assert mask.dtype == np.uint8 and np.isin(mask, (0, 1)).all()


if __name__ == "__main__":
    main()
