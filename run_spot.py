"""Execute a pipeline command with a recoverable Cloud Storage checkpoint."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent
DIRECTORIES = ("estado", "output")


def gcloud(*args, capture=False):
    return subprocess.run(
        ["gcloud", "storage", *args], check=True, text=True,
        stdout=subprocess.PIPE if capture else None,
    ).stdout


def restore(snapshot):
    with zipfile.ZipFile(snapshot) as archive:
        names = archive.namelist()
        if any(Path(name).is_absolute() or ".." in Path(name).parts
               or Path(name).parts[0] not in DIRECTORIES for name in names):
            raise ValueError("Rutas inesperadas en el checkpoint")
        if archive.testzip() is not None:
            raise ValueError("Checkpoint dañado")
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            archive.extractall(directory)
            for name in DIRECTORIES:
                source = Path(directory) / name
                target = ROOT / name
                if target.exists():
                    shutil.rmtree(target)
                if source.exists():
                    source.rename(target)


def save(snapshot):
    with zipfile.ZipFile(snapshot, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in DIRECTORIES:
            directory = ROOT / name
            if directory.exists():
                archive.write(directory, name)
                for path in sorted(directory.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--iniciar", action="store_true")
    parser.add_argument("command", choices=("entrenar_base", "procesar", "cerrar"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    remote = options.checkpoint
    if not remote.startswith("gs://") or not remote.endswith(".zip"):
        parser.error("--checkpoint requiere la URI completa de un objeto .zip")
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        snapshot = Path(directory) / "checkpoint.zip"
        if options.iniciar:
            generation = "0"
            save(snapshot)
            gcloud("cp", "--if-generation-match=0", str(snapshot), remote)
            generation = gcloud("objects", "describe", remote, "--format=value(generation)", capture=True).strip()
        else:
            generation = gcloud("objects", "describe", remote, "--format=value(generation)", capture=True).strip()
            if not generation.isdecimal():
                raise RuntimeError("No se pudo identificar la generación del checkpoint")
            gcloud("cp", f"{remote}#{generation}", str(snapshot))
            restore(snapshot)
        subprocess.run([sys.executable, str(ROOT / "main.py"), options.command, *options.args],
                       cwd=ROOT, check=True)
        save(snapshot)
        gcloud("cp", f"--if-generation-match={generation}", str(snapshot), remote)
        print(f"Checkpoint confirmado en {remote}", flush=True)


if __name__ == "__main__":
    main()
