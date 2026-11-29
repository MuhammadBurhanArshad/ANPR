#!/usr/bin/env python3
"""
ANPR Alwaysdata Deployment Engine
- Bundles the Flask ANPR project into app.zip (skipping local caches, venvs, and runtime data).
- Uploads app.zip to Alwaysdata over SFTP and extracts it remotely via SSH.
- Optionally creates/updates the remote Python virtualenv when requirements.txt changes.
- Touches tmp/restart.txt to trigger Alwaysdata WSGI reload.
"""

import argparse
import hashlib
import json
import os
import posixpath
import sys
import zipfile

import paramiko

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
ENV_PATH = os.path.join(SCRIPT_DIR, ".env.deploy")
CACHE_PATH = os.path.join(SCRIPT_DIR, ".deploy_cache.json")
BUNDLE_PATH = os.path.join(SCRIPT_DIR, "app.zip")

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".vscode",
    ".idea",
    "scripts",
    "tests",
}

EXCLUDED_FILES = {
    ".env",
    ".env.deploy",
    ".DS_Store",
    "Thumbs.db",
    "app.zip",
}


def load_env(path: str) -> dict[str, str]:
    config: dict[str, str] = {}
    if not os.path.exists(path):
        return config
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                v = v[1:-1]
            config[k] = v
    return config


def load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_cache(cache: dict) -> None:
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def file_md5(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def should_skip(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").strip("/")
    parts = norm.split("/")
    if any(p in EXCLUDED_DIRS for p in parts):
        return True
    name = parts[-1]
    if name in EXCLUDED_FILES or name.endswith((".pyc", ".pyo", ".log", ".zip")):
        return True
    # Keep directory structure (.gitkeep), skip runtime uploaded/generated images
    if norm.startswith(("data/raw/", "outputs/detections/", "outputs/records/")) and name != ".gitkeep":
        return True
    return False


def build_bundle() -> int:
    count = 0
    with zipfile.ZipFile(BUNDLE_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(PROJECT_ROOT):
            rel_root = os.path.relpath(root, PROJECT_ROOT)
            if rel_root == ".":
                rel_root = ""
            dirs[:] = [
                d for d in dirs
                if not should_skip(os.path.join(rel_root, d) if rel_root else d)
            ]
            for file in files:
                rel_file = os.path.join(rel_root, file) if rel_root else file
                if should_skip(rel_file):
                    continue
                full_path = os.path.join(root, file)
                zf.write(full_path, rel_file.replace("\\", "/"))
                count += 1
    return count


def run_ssh(client: paramiko.SSHClient, cmd: str) -> int:
    print(f"  $ {cmd}")
    _, stdout, stderr = client.exec_command(cmd)
    for line in iter(stdout.readline, ""):
        print(f"    {line.rstrip()}")
    err = stderr.read().decode("utf-8", errors="replace").strip()
    if err:
        for line in err.splitlines():
            print(f"    [stderr] {line}")
    return stdout.channel.recv_exit_status()


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy ANPR to Alwaysdata via SFTP/SSH.")
    parser.add_argument("--dry-run", action="store_true", help="Build bundle locally without uploading.")
    parser.add_argument("--force-pip", action="store_true", help="Force remote pip install -r requirements.txt.")
    parser.add_argument("--no-restart", action="store_true", help="Skip touching tmp/restart.txt.")
    args = parser.parse_args()

    cfg = load_env(ENV_PATH)
    host = cfg.get("SSH_HOST", "").strip()
    port = int(cfg.get("SSH_PORT", "22") or "22")
    user = cfg.get("SSH_USER", "").strip()
    password = cfg.get("SSH_PASS", "").strip()
    key_path = os.path.expanduser(cfg.get("SSH_KEY_PATH", "").strip())
    remote_dir = cfg.get("REMOTE_APP_DIR", "anpr").strip().strip("/")
    remote_python = cfg.get("REMOTE_PYTHON_BIN", "python3").strip()
    remote_venv = cfg.get("REMOTE_VENV_DIR", "venv").strip().strip("/")
    run_pip_cfg = cfg.get("RUN_REMOTE_PIP_INSTALL", "true").lower() in ("true", "1", "yes")
    restart_cfg = cfg.get("RESTART_APP", "true").lower() in ("true", "1", "yes")

    if not host or not user or "<your-account>" in host or "<your-account>" in user:
        print("[ERROR] Please set SSH_HOST and SSH_USER in scripts/deploy/.env.deploy")
        return 1

    print("[1/4] Building deployment bundle (app.zip)...")
    file_count = build_bundle()
    size_kb = os.path.getsize(BUNDLE_PATH) / 1024
    print(f"      Bundled {file_count} files ({size_kb:.1f} KB).")

    if args.dry_run:
        print("[DRY RUN] Skipping upload and remote commands.")
        return 0

    print(f"[2/4] Connecting to {user}@{host}:{port}...")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    connect_kwargs: dict = {"hostname": host, "port": port, "username": user, "timeout": 20}
    if key_path and os.path.exists(key_path):
        connect_kwargs["key_filename"] = key_path
    if password:
        connect_kwargs["password"] = password
    client.connect(**connect_kwargs)

    try:
        # Resolve remote home directory
        _, out, _ = client.exec_command("pwd")
        remote_home = out.read().decode().strip() or f"/home/{user}"
        remote_app_path = posixpath.join(remote_home, remote_dir)
        remote_zip_path = posixpath.join(remote_app_path, "app.zip")

        if run_ssh(client, f"mkdir -p '{remote_app_path}'") != 0:
            print("[ERROR] Failed to create remote directory.")
            return 1

        print(f"[3/4] Uploading app.zip to {remote_app_path}...")
        sftp = client.open_sftp()
        sftp.put(BUNDLE_PATH, remote_zip_path)
        sftp.close()

        extract_cmd = (
            f"cd '{remote_app_path}' && "
            f"{remote_python} -m zipfile -e app.zip . && "
            f"rm -f app.zip"
        )
        if run_ssh(client, extract_cmd) != 0:
            print("[ERROR] Failed to extract app.zip remotely.")
            return 1

        cache = load_cache()
        server_req = os.path.join(PROJECT_ROOT, "requirements-server.txt")
        req_file = "requirements-server.txt" if os.path.exists(server_req) else "requirements.txt"
        req_path = os.path.join(PROJECT_ROOT, req_file)
        req_md5 = file_md5(req_path)
        req_changed = req_md5 != cache.get("requirements_md5")

        if run_pip_cfg and (args.force_pip or req_changed):
            print(f"[4/4] Updating remote virtualenv & dependencies ({req_file})...")
            pip_cmd = (
                f"cd '{remote_app_path}' && "
                f"([ -d '{remote_venv}' ] || {remote_python} -m venv '{remote_venv}') && "
                f"'{remote_venv}/bin/pip' install --no-cache-dir --upgrade pip && "
                f"'{remote_venv}/bin/pip' install --no-cache-dir -r '{req_file}'"
            )
            if run_ssh(client, pip_cmd) != 0:
                print("[ERROR] Remote pip install failed.")
                return 1
            cache["requirements_md5"] = req_md5
            save_cache(cache)
        else:
            print(f"[4/4] Skipping pip install ({req_file} unchanged).")

        if restart_cfg and not args.no_restart:
            run_ssh(client, f"mkdir -p '{remote_app_path}/tmp' && touch '{remote_app_path}/tmp/restart.txt'")

        print("\n✅ Deployment complete!")
    finally:
        client.close()
        if os.path.exists(BUNDLE_PATH):
            os.remove(BUNDLE_PATH)

    return 0


if __name__ == "__main__":
    sys.exit(main())
