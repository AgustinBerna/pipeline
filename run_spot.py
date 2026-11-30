"""Execute a pipeline command with a recoverable Cloud Storage checkpoint."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile


ROOT = Path(__file__).resolve().parent
DIRECTORIES = ("estado", "output")
CACHE = ROOT / ".spot-cache"


def gcloud(*args, capture=False):
    env = os.environ.copy()
    # La condición de generación debe aplicarse al objeto final, no a sus partes.
    if args[0] == "cp" and any(arg.startswith("--if-generation-match=") for arg in args):
        env["CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED"] = "False"
    return subprocess.run(
        ["gcloud", "storage", *args], check=True, text=True,
        stdout=subprocess.PIPE if capture else None, env=env,
    ).stdout


def restore(snapshot):
    with zipfile.ZipFile(snapshot) as archive:
        names = archive.namelist()
        if any(Path(name).is_absolute() or ".." in Path(name).parts
               or Path(name).parts[0] not in DIRECTORIES for name in names):
            raise ValueError("Rutas inesperadas en el checkpoint")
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
    with zipfile.ZipFile(snapshot, "w", zipfile.ZIP_STORED) as archive:
        for name in DIRECTORIES:
            directory = ROOT / name
            if directory.exists():
                archive.write(directory, name)
                for path in sorted(directory.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(ROOT))


def require_local_disk(path):
    fs = subprocess.check_output(
        ["findmnt", "-n", "-T", str(path), "-o", "FSTYPE"], text=True,
    ).strip()
    if not fs or fs.startswith(("fuse", "nfs", "cifs", "smb")):
        raise ValueError(f"Se necesita disco local para {path}; filesystem: {fs}")


def describe(remote):
    info = json.loads(gcloud("objects", "describe", remote, "--format=json", capture=True))
    generation = str(info.get("generation", ""))
    if not generation.isdecimal():
        raise RuntimeError("No se pudo identificar la generación del checkpoint")
    return generation, info.get("md5_hash", info.get("md5Hash"))


def stage_parquet(remote):
    if not remote.startswith("gs://"):
        raise ValueError("--parquet-remoto requiere una URI gs://")
    key = hashlib.sha256(remote.encode()).hexdigest()[:16]
    directory = CACHE / "datasets" / key
    directory.mkdir(parents=True, exist_ok=True)
    if remote.endswith(".parquet"):
        local = directory / "historico.parquet"
        if not local.exists():
            tmp = local.with_suffix(".tmp")
            gcloud("cp", remote, str(tmp))
            tmp.replace(local)
        return local
    gcloud("rsync", "--recursive", remote, str(directory))
    if not any(directory.rglob("*.parquet")):
        raise ValueError(f"El prefijo {remote} no contiene archivos Parquet")
    return directory


def fetch_input(uri, month):
    if not uri.startswith("gs://") or not (len(month) == 6 and month.isascii() and month.isdigit()):
        raise ValueError("--input-remoto requiere gs:// y procesar requiere un mes AAAAMM")
    local = ROOT / "input" / f"{month}.csv"
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(".tmp")
    gcloud("cp", uri, str(tmp))
    tmp.replace(local)


def mark_uploaded(snapshot, remote, marker):
    with snapshot.open("rb") as handle:
        md5 = hashlib.md5()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            md5.update(block)
        digest = base64.b64encode(md5.digest()).decode()
    generation, remote_md5 = describe(remote)
    if digest == remote_md5:
        marker.write_text(json.dumps([remote, generation]), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--iniciar", action="store_true")
    parser.add_argument("--experimento-senales", choices=("control", "nuevas", "baja2", "m3_b2_exacto", "m3_b2_sin_b1", "m3_b2_peso3", "n1_semillas", "n1_bo", "n1_6m_lags", "n1_multiclase", "nulos_activas", "junio_ffill", "ffill_rotas_100", "ffill_solo_estado", "m3_sin_stack"))
    parser.add_argument("--base-multiclase", choices=("n1_semillas", "n1_6m_lags"))
    parser.add_argument("--config-n1", type=Path, default=Path("resultados/bo_nivel1_best.json"))
    parser.add_argument("--sampling-experimento", type=float, default=0.15)
    parser.add_argument("--parquet-remoto", help="Parquet o prefijo inmutable en gs:// para entrenar_base")
    parser.add_argument("--input-remoto", help="CSV mensual en gs:// para procesar")
    parser.add_argument("command", choices=("entrenar_base", "procesar", "cerrar"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    remote = options.checkpoint
    if not remote.startswith("gs://") or not remote.endswith(".zip"):
        parser.error("--checkpoint requiere la URI completa de un objeto .zip")
    if options.parquet_remoto and (options.command != "entrenar_base" or options.args):
        parser.error("--parquet-remoto reemplaza a --dataset en entrenar_base")
    if options.input_remoto and (options.command != "procesar" or not options.args):
        parser.error("--input-remoto requiere procesar AAAAMM")
    if bool(options.base_multiclase) != (options.experimento_senales == "n1_multiclase"):
        parser.error("--base-multiclase es obligatorio y exclusivo de n1_multiclase")
    options.config_n1 = options.config_n1.resolve()
    require_local_disk(ROOT)
    for name in (*DIRECTORIES, "input"):
        path = ROOT / name
        if path.exists():
            require_local_disk(path)
    CACHE.mkdir(exist_ok=True)
    require_local_disk(CACHE)
    # Evita que dos comandos de la misma VM modifiquen los directorios a la vez.
    import fcntl
    with (CACHE / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options, remote)


def run(options, remote):
    marker = CACHE / "checkpoint.json"
    with tempfile.TemporaryDirectory(dir=CACHE) as directory:
        snapshot = Path(directory) / "checkpoint.zip"
        started = time.monotonic()
        if options.iniciar:
            marker.unlink(missing_ok=True)
            save(snapshot)
            gcloud("cp", "--if-generation-match=0", str(snapshot), remote)
            generation, _ = describe(remote)
        else:
            generation, _ = describe(remote)
            local_match = marker.exists() and json.loads(marker.read_text(encoding="utf-8")) == [remote, generation]
            marker.unlink(missing_ok=True)
            if local_match and all((ROOT / name).is_dir() for name in DIRECTORIES):
                print("Checkpoint: se reutiliza el estado local confirmado", flush=True)
            else:
                gcloud("cp", f"{remote}#{generation}", str(snapshot))
                restore(snapshot)
        print(f"Checkpoint preparado en {time.monotonic() - started:.1f}s", flush=True)

        args = options.args
        if options.parquet_remoto:
            args = ["--dataset", str(stage_parquet(options.parquet_remoto))]
        if options.input_remoto:
            fetch_input(options.input_remoto, args[0])
        started = time.monotonic()
        if (ROOT / "estado" / "experimento_senales.json").exists() and not options.experimento_senales:
            raise ValueError("Este checkpoint requiere --experimento-senales")
        comando = [sys.executable, str(ROOT / "main.py")]
        if options.experimento_senales:
            comando = [sys.executable, str(ROOT / "exp_senales.py"), "correr",
                       "--config-n1", str(options.config_n1)]
            if options.base_multiclase:
                comando.extend(["--base-multiclase", options.base_multiclase])
            comando.extend([options.experimento_senales, str(options.sampling_experimento)])
        subprocess.run([*comando, options.command, *args], cwd=ROOT, check=True)
        print(f"Pipeline e informe: {time.monotonic() - started:.1f}s", flush=True)

        started = time.monotonic()
        save(snapshot)
        gcloud("cp", f"--if-generation-match={generation}", str(snapshot), remote)
        mark_uploaded(snapshot, remote, marker)
        print(f"Checkpoint confirmado en {remote} ({time.monotonic() - started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
