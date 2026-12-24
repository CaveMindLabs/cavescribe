"""Sets Cloudflare up for the deployment, through its API: two tunnels (the front's, run on the server; the
reader's, run on the machine that has the model), their names in DNS, and Cloudflare Access on the reader's
name, where only the front's service token passes.

Reads ZONE, FRONT_HOST and READER_HOST from deploy/secrets.env and writes the tunnels' tokens and the keys
into the same file, which git ignores. Running it again reuses what exists and keeps the keys already written.

    export CLOUDFLARE_API_TOKEN=...
    bash scripts/lab.sh --cpu python deploy/cloudflare.py --check   # reads only: can the token see it all?
    bash scripts/lab.sh --cpu python deploy/cloudflare.py

The token's rights: on the zone, DNS Edit; on the account, Cloudflare Tunnel Edit, Access: Apps and Policies
Edit, Access: Service Tokens Edit. A DNS record of the same name that this script did not make is never
overwritten (it stops and says so), and nothing else in the zone is touched.
"""

import json
import os
import secrets
import sys
from pathlib import Path

import httpx

OUT = Path(__file__).with_name("secrets.env")
api = httpx.Client(base_url="https://api.cloudflare.com/client/v4", timeout=30,
                   headers={"Authorization": f"Bearer {os.environ.get('CLOUDFLARE_API_TOKEN', '')}"})


def saved() -> dict:
    lines = OUT.read_text(encoding="utf-8").splitlines() if OUT.exists() else []
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def save(**values: str) -> None:
    """Each value on its own line: changed in place, or added at the end; the comments stay."""
    lines = OUT.read_text(encoding="utf-8").splitlines()
    for name, value in values.items():
        at = next((k for k, line in enumerate(lines) if line.startswith(f"{name}=")), None)
        if at is None:
            lines.append(f"{name}={value}")
        else:
            lines[at] = f"{name}={value}"
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def call(method: str, path: str, **options):
    data = api.request(method, path, **options).json()
    if not data.get("success"):
        sys.exit(f"{method} {path}: {json.dumps(data.get('errors'))[:600]}")
    return data["result"]


def tunnel(account: str, zone_id: str, name: str, host: str, service: str) -> str:
    found = call("GET", f"/accounts/{account}/cfd_tunnel", params={"name": name, "is_deleted": "false"})
    made = found[0] if found else call("POST", f"/accounts/{account}/cfd_tunnel", json={"name": name, "config_src": "cloudflare"})
    ingress = [{"hostname": host, "service": service}, {"service": "http_status:404"}]
    call("PUT", f"/accounts/{account}/cfd_tunnel/{made['id']}/configurations", json={"config": {"ingress": ingress}})
    record = {"type": "CNAME", "name": host, "content": f"{made['id']}.cfargotunnel.com", "proxied": True,
              "comment": "cavescribe"}
    existing = call("GET", f"/zones/{zone_id}/dns_records", params={"name": host})
    if existing and existing[0].get("comment") != "cavescribe":
        sys.exit(f"{host} already has a DNS record that is not cavescribe's: left untouched, nothing more done")
    if existing:
        call("PUT", f"/zones/{zone_id}/dns_records/{existing[0]['id']}", json=record)
    else:
        call("POST", f"/zones/{zone_id}/dns_records", json=record)
    print(f"tunnel {name}: {host} -> {service}")
    return call("GET", f"/accounts/{account}/cfd_tunnel/{made['id']}/token")


def zone_of(name: str) -> tuple[str, str]:
    zones = call("GET", "/zones", params={"name": name})
    if not zones:
        sys.exit(f"the token does not see the zone {name}")
    return zones[0]["id"], zones[0]["account"]["id"]


def check(known: dict) -> None:
    """Reads only: whether the token reaches each thing this script changes."""
    zone_id, account = zone_of(known["ZONE"])
    for label, path, params in [
            ("DNS records", f"/zones/{zone_id}/dns_records", {"name": known["FRONT_HOST"]}),
            ("tunnels", f"/accounts/{account}/cfd_tunnel", {"is_deleted": "false"}),
            ("Access service tokens", f"/accounts/{account}/access/service_tokens", None),
            ("Access policies", f"/accounts/{account}/access/policies", None),
            ("Access applications", f"/accounts/{account}/access/apps", None)]:
        data = api.get(path, params=params).json()
        print(f"{label}: {'readable' if data.get('success') else 'REFUSED ' + json.dumps(data.get('errors'))[:200]}")
    for host in (known["FRONT_HOST"], known["READER_HOST"]):
        found = call("GET", f"/zones/{zone_id}/dns_records", params={"name": host})
        print(f"{host}: {'free' if not found else 'TAKEN, ' + found[0]['type'] + ' ' + str(found[0].get('comment'))}")


def main() -> None:
    known = saved()
    missing = [name for name in ("ZONE", "FRONT_HOST", "READER_HOST") if not known.get(name)]
    if missing or not os.environ.get("CLOUDFLARE_API_TOKEN"):
        sys.exit("needed: CLOUDFLARE_API_TOKEN in the environment, and in deploy/secrets.env (copied from "
                 "deploy/secrets.env.example): " + ", ".join(missing or ["nothing more"]))
    if "--check" in sys.argv:
        return check(known)
    zone_id, account = zone_of(known["ZONE"])
    front, reader = known["FRONT_HOST"], known["READER_HOST"]
    save(FRONT_TUNNEL_TOKEN=tunnel(account, zone_id, "cavescribe-front", front, "http://front:8360"))
    save(READER_TUNNEL_TOKEN=tunnel(account, zone_id, "cavescribe-reader", reader, "http://reader:8361"))
    if not known.get("CF_ACCESS_CLIENT_SECRET"):  # its secret is shown once only: saved at once
        token = call("POST", f"/accounts/{account}/access/service_tokens", json={"name": "cavescribe-front", "duration": "8760h"})
        save(CF_ACCESS_TOKEN_ID=token["id"], CF_ACCESS_CLIENT_ID=token["client_id"], CF_ACCESS_CLIENT_SECRET=token["client_secret"])
        known = saved()
    policies = call("GET", f"/accounts/{account}/access/policies")
    policy = next((p for p in policies if p["name"] == "cavescribe: the front only"), None) or call(
        "POST", f"/accounts/{account}/access/policies",
        json={"name": "cavescribe: the front only", "decision": "non_identity",
              "include": [{"service_token": {"token_id": known["CF_ACCESS_TOKEN_ID"]}}]})
    app = {"name": "cavescribe reader", "domain": reader, "type": "self_hosted", "session_duration": "24h",
           "policies": [{"id": policy["id"], "precedence": 1}]}
    apps = call("GET", f"/accounts/{account}/access/apps")
    found = next((a for a in apps if a.get("domain") == reader), None)
    call("PUT", f"/accounts/{account}/access/apps/{found['id']}", json=app) if found else call(
        "POST", f"/accounts/{account}/access/apps", json=app)
    print(f"Access on {reader}: the front's service token only")
    save(READER_KEY=known.get("READER_KEY") or secrets.token_hex(32), READER_URL=f"https://{reader}")
    print(f"written: {OUT} (never in git)")


if __name__ == "__main__":
    main()
