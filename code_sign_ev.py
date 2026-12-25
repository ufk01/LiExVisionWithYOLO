import os
import shutil
import subprocess
from pathlib import Path
from enums.config import GlobalValues


def find_signtool() -> str:
    env_path = os.environ.get(GlobalValues.SIGNTOOL_PATH.value)
    if env_path and Path(env_path).exists():
        return env_path

    in_path = shutil.which("signtool.exe")
    if in_path:
        return in_path

    kits_root = Path(r"C:\Program Files (x86)\Windows Kits\10\bin")
    candidates = sorted(kits_root.glob(r"*\x64\signtool.exe"), reverse=True)
    if not candidates:
        raise FileNotFoundError("signtool.exe bulunamadı.")
    return str(candidates[0])


def sign_dist(
    dist_dir: Path | str | None = None,
    dry_run: bool = False,
    verify: bool = False,
    continue_on_error: bool = False,
) -> None:
    target_dir = Path(dist_dir if dist_dir is not None else GlobalValues.DIST_DIR.value)
    if not target_dir.exists():
        raise FileNotFoundError(f"Dizin bulunamadı: {target_dir}")

    exts = {e.lower() for e in GlobalValues.SIGN_EXTS.value}
    files = sorted(
        p for p in target_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    )

    if not files:
        print(f"İmzalanacak dosya bulunamadı: {target_dir}")
        return

    signtool = None if dry_run else find_signtool()
    failed: list[Path] = []

    for file_path in files:
        cmd = [
            signtool or "signtool.exe",
            "sign",
            "/n", GlobalValues.SUBJECT_NAME.value,
            "/fd", "sha256",
            "/td", "sha256",
            "/tr", GlobalValues.TIMESTAMP_URL.value,
            str(file_path),
        ]

        if dry_run:
            print(f"[DRY-RUN] {' '.join(cmd)}")
            continue

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            failed.append(file_path)
            print(f"[HATA] {file_path}\n{result.stdout}\n{result.stderr}")
            if not continue_on_error:
                break
        else:
            print(f"[OK]   {file_path}")
            if verify:
                v_res = subprocess.run(
                    [signtool, "verify", "/pa", str(file_path)],
                    capture_output=True,
                    text=True,
                )
                if v_res.returncode != 0:
                    failed.append(file_path)
                    print(f"[VERIFY HATA] {file_path}\n{v_res.stdout}\n{v_res.stderr}")

    if dry_run:
        print(f"Dry-run tamamlandı: {len(files)} dosya listelendi.")
        return

    signed_ok = len(files) - len(set(failed))
    print(f"Tamamlandı: {signed_ok}/{len(files)} dosya imzalandı.")
    if failed:
        raise RuntimeError(f"{len(set(failed))} dosya imzalanamadı.")


if __name__ == "__main__":
    sign_dist()