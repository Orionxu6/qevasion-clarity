"""Download a public checkpoint only. No auth, token or custom model code."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
def check(p, entry):
    if not p.is_file() or p.stat().st_size!=entry["bytes"]:
        return False
    sha = entry.get("sha256")
    if sha:
        h = hashlib.sha256()
    else:
        h = hashlib.sha1(f"blob {entry['bytes']}\0".encode())
    with p.open("rb") as src:
        for block in iter(lambda:src.read(4<<20),b""):
            h.update(block)
    return h.hexdigest()==(sha or entry["blob"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name",choices=["large","mnli"])
    parser.add_argument("--public-endpoint",default="https://huggingface.co")
    args=parser.parse_args()
    d=json.loads(Path(f"configs/checkpoints/{args.name}.json").read_text())
    root=Path(f"checkpoints/{args.name}")
    root.mkdir(exist_ok=True,parents=True)
    for name,info in sorted(d["files"].items(),key=lambda item:item[1]["bytes"]):
        path = root/name
        if not check(path,info):
            print(f"Fetching {name}, {info['bytes']} bytes",flush=True)
            tmp = root/(name+".part")
            url = f"{args.public_endpoint}/{d['name']}/resolve/{d['revision']}/{name}"
            subprocess.run(["curl","-q","--proto","=https","--proto-redir","=https","-fLsS",
                            "--retry","3","--connect-timeout","12","--max-time","2100",
                            "-o",str(tmp),url],check=True)
            if not check(tmp,info):
                raise RuntimeError(f"Incorrect content for {name}, file not installed")
            tmp.replace(path)
        print(f"verified {name}",flush=True)
if __name__=="__main__":
    main()
