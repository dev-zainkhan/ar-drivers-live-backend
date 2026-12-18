"""Make a self-signed HTTPS certificate for the server (phase B, 2026-12-09).

Why: phone browsers give the camera page its motion sensors (devicemotion) and GPS speed
(geolocation) only on an HTTPS page. On plain http:// the camera page still streams video, it
just sends no sensors. HTTPS is OFF by default; start it with run_server.bat https.

    .venv\\Scripts\\python.exe server\\tools\\make_cert.py            (this laptop's addresses)
    .venv\\Scripts\\python.exe server\\tools\\make_cert.py 192.168.1.5

Writes server/data/certs/cert.pem and key.pem (valid 825 days) using openssl, which comes with
Git for Windows (C:\\Program Files\\Git\\usr\\bin\\openssl.exe). Each phone must open
https://<laptop>:8443/camera once and accept the warning ("Advanced > Proceed"): the certificate
is not from a known authority. iPhones may need the certificate installed and trusted
(Settings > General > About > Certificate Trust Settings). Not yet tried on a real phone.
"""
from __future__ import annotations

import argparse
import ipaddress
import shutil
import socket
import subprocess
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1]
CERT_DIR = SERVER / "data" / "certs"
GIT_OPENSSL = [Path(r"C:\Program Files\Git\usr\bin\openssl.exe"), Path(r"C:\Program Files\Git\mingw64\bin\openssl.exe")]


def find_openssl() -> str | None:
    """Find openssl (comes with Git for Windows)."""
    found = shutil.which("openssl")
    if found:
        return found
    for p in GIT_OPENSSL:
        if p.exists():
            return str(p)
    return None


def local_addresses() -> list[str]:
    """This laptop's IPv4 addresses (the phones reach it on one of them) plus localhost."""
    ips = {"127.0.0.1"}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:  # the address used for the default route (no packet is sent)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(ips)


def san(hosts: list[str]) -> str:
    """subjectAltName value: IP: for addresses, DNS: for names. Phones check this, not the CN."""
    parts = []
    for h in dict.fromkeys(hosts):
        try:
            ipaddress.ip_address(h)
            parts.append(f"IP:{h}")
        except ValueError:
            parts.append(f"DNS:{h}")
    return ",".join(parts)


def openssl_args(openssl: str, hosts: list[str], cert: Path, key: Path, days: int = 825) -> list[str]:
    """The openssl command for a self-signed certificate."""
    return [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256", "-days", str(days),
            "-keyout", str(key), "-out", str(cert), "-subj", "/CN=Driving Assistant (self-signed)",
            "-addext", f"subjectAltName={san(hosts)}"]


def main() -> int:
    """Make the HTTPS certificate phones need to send motion sensors."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hosts", nargs="*", help="addresses or names the phones use (default: this laptop's)")
    ap.add_argument("--out", type=Path, default=CERT_DIR)
    a = ap.parse_args()
    openssl = find_openssl()
    if not openssl:
        print("openssl not found. Install Git for Windows (it has openssl) or put openssl on PATH.")
        return 1
    hosts = a.hosts or local_addresses()
    hosts += ["localhost"]
    a.out.mkdir(parents=True, exist_ok=True)
    cert, key = a.out / "cert.pem", a.out / "key.pem"
    r = subprocess.run(openssl_args(openssl, hosts, cert, key), capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        return r.returncode
    print(f"wrote {cert} and {key} for {', '.join(dict.fromkeys(hosts))}")
    print("start the server with: run_server.bat https   (then open https://<laptop>:8443/camera on each phone)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
