import json
import platform
import secrets
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import yaml

SEARXNG_CONTAINER = "searxng"
SEARXNG_IMAGE = "searxng/searxng:latest"
SEARXNG_PORT = 8080

SEARXNG_DIR = Path.home() / ".config" / "diary-ai" / "searxng"
SEARXNG_SETTINGS = SEARXNG_DIR / "settings.yml"

def configure_searxng() -> None:
    """Create or update SearXNG configuration."""

    SEARXNG_DIR.mkdir(parents=True, exist_ok=True)

    if SEARXNG_SETTINGS.exists():
        with SEARXNG_SETTINGS.open("r") as f:
            settings = yaml.safe_load(f) or {}
    else:
        settings = {}

    settings["use_default_settings"] = True

    server = settings.setdefault("server", {})

    server.setdefault(
        "secret_key",
        secrets.token_urlsafe(32)
    )

    server["limiter"] = False
    server["image_proxy"] = True

    search = settings.setdefault("search", {})

    search["formats"] = ["html", "json"]

    with SEARXNG_SETTINGS.open("w") as f:
        yaml.safe_dump(
            settings,
            f,
            sort_keys=False
        )

    print("SearXNG configuration updated.")
    print("JSON API enabled.")

def docker_is_running() -> bool:
    if not shutil.which("docker"):
        return False

    result = subprocess.run(
        ["docker", "info"],
        capture_output=True,
        check=False
    )
    return result.returncode == 0


def fix_docker_credentials() -> None:
    config = Path.home() / ".docker" / "config.json"

    if not config.exists():
        return

    data = json.loads(config.read_text())

    if data.get("credsStore") == "desktop":
        shutil.copy2(config, config.with_suffix(".json.bak"))

        del data["credsStore"]
        config.write_text(json.dumps(data, indent=2))


def ensure_docker_installed() -> None:
    """Install and start Docker on macOS or Linux."""

    system = platform.system().lower()

    if not shutil.which("docker"):

        print("Docker not found. Installing...")

    if platform.system() == "Darwin":

        mac_version = platform.mac_ver()[0]
        major_version = int(mac_version.split(".")[0])

        brew = shutil.which("brew")
        if not brew:
            raise RuntimeError("Please install Homebrew first.")

        if major_version >= 14:
            subprocess.run(
                [brew, "install", "--cask", "docker"],
                check=True
            )

            # Start Docker Desktop
            subprocess.run(
                ["open", "-a", "Docker"],
                check=True
            )

        else:
            raise RuntimeError(
                "Docker Desktop is not supported on macOS versions < 14. ")

        if not docker_is_running():
            raise RuntimeError("Docker runtime failed to start.")

    elif system == "linux":

        if shutil.which("apt-get"):
            subprocess.run(
                ["sudo", "apt-get", "update"],
                check=True
            )
            subprocess.run(
                ["sudo", "apt-get", "install", "-y", "docker.io"],
                check=True
            )

        elif shutil.which("dnf"):
            subprocess.run(
                ["sudo", "dnf", "install", "-y", "docker"],
                check=True
            )

        else:
            raise RuntimeError(
                "Unsupported Linux package manager."
            )

        # Start Docker service
        subprocess.run(
                    ["sudo", "systemctl", "enable", "--now", "docker"],
                    check=True
                )

    else:
        raise RuntimeError(f"Unsupported OS: {system}")

    # Wait for Docker daemon
    for _ in range(60):
        result = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False
        )

        if result.returncode == 0:
            print("Docker is ready!")
            return

        time.sleep(2)

    raise RuntimeError("Docker failed to start.")

def install_searxng() -> None:
    """Install and start SearXNG using Docker."""

    configure_searxng()

    # Check Docker availability
    if shutil.which("docker") is None:
        raise RuntimeError(
            "Docker is not installed. Install Docker first: "
            "https://docs.docker.com/get-docker/"
        )

    # Check Docker daemon
    try:
        subprocess.run(
            ["docker", "info"],
            capture_output=True,
            check=True,
        )
    except subprocess.CalledProcessError:
        raise RuntimeError(
            "Docker daemon is not running or the current user "
            "does not have permission to access Docker."
        )

    # Create configuration directory
    SEARXNG_DIR.mkdir(parents=True, exist_ok=True)

    # Check whether container exists
    existing = subprocess.run(
        [
            "docker", "ps", "-aq",
            "--filter", f"name=^{SEARXNG_CONTAINER}$",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    if existing.stdout.strip():

        # Check whether container is running
        running = subprocess.run(
            [
                "docker", "ps", "-q",
                "--filter", f"name=^{SEARXNG_CONTAINER}$",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        if running.stdout.strip():
            print("SearXNG is already running. Restarting...")

            subprocess.run(
                ["docker", "restart", SEARXNG_CONTAINER],
                check=True,
            )

        else:
            print("Starting existing SearXNG container...")

            subprocess.run(
                ["docker", "start", SEARXNG_CONTAINER],
                check=True,
            )

    else:
        print("Creating SearXNG container...")

        subprocess.run(
            [
                "docker", "run",
                "-d",
                "--name", SEARXNG_CONTAINER,
                "--restart", "unless-stopped",
                "-p", f"{SEARXNG_PORT}:8080",
                "-v",
                f"{SEARXNG_SETTINGS}:/etc/searxng/settings.yml:ro",
                SEARXNG_IMAGE,
            ],
            check=True,
        )

    print("SearXNG is ready!")
    print(f"URL: http://localhost:{SEARXNG_PORT}")

    print("SearXNG installed successfully!")
    print(f"URL: http://localhost:{SEARXNG_PORT}")


def install_ollama() -> bool:
    system = platform.system()

    if system not in ("Darwin", "Linux"):
        raise OSError(f"Unsupported OS: {system}")

    # Check whether Ollama is already installed
    if shutil.which("ollama"):
        print("Ollama is already installed.")
        
        # Start Ollama only if the daemon isn't running
        try:
            subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                check=True,
                timeout=5
            )
            print("Ollama daemon is already running.")
            return True
        except (subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                OSError):
            print("Starting Ollama daemon...")
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True
            )
            return True

    print(f"Installing Ollama on {system}...")

    if system == "Darwin":
        # macOS: Install through Homebrew
        if not shutil.which("brew"):
            raise RuntimeError(
                "Homebrew is not installed. "
                "Install it from https://brew.sh"
            )

        subprocess.run(
            ["brew", "install", "ollama"],
            check=True
        )

        # Start Ollama as a background service
        subprocess.run(
            ["brew", "services", "start", "ollama"],
            check=True
        )

    elif system == "Linux":
        # Linux: Use official Ollama installer
        url = "https://ollama.com/install.sh"

        with urllib.request.urlopen(url) as response:
            install_script = response.read().decode("utf-8")

        subprocess.run(
            ["sh"],
            input=install_script,
            text=True,
            check=True
        )

    if not shutil.which("ollama"):
        raise RuntimeError("Ollama installation failed.")

    print("Ollama installed successfully.")
    return True
