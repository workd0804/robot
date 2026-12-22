"""가중치 받기·확인 (재강 개인 저장소용, 12-20).

가중치(.pt)는 git에 넣지 않고 GitHub 릴리스에 올려 둔다. 어느 릴리스의 어느 파일인지는 models/weights.json.
비공개 저장소라 GitHub CLI 로그인이 필요하다: https://cli.github.com 설치 후 `gh auth login`.

    python get_weights.py fetch   # weights.json과 다른 파일만 받아 models/ 아래에 채움
    python get_weights.py check   # 가진 파일이 weights.json과 같은지 확인

릴리스 파일 이름 = 폴더 이름-파일 이름 (예: 2_state/state_d3_s1.pt → 2_state-state_d3_s1.pt).
COCO 보조 모델(yolo26s_coco.pt)은 직접 학습한 것이 아니라 릴리스에 없다. weights.json의 "external" 참고.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
MANIFEST = MODELS / "weights.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def status(man: dict) -> dict:
    out = {}
    for rel, want in man["files"].items():
        p = MODELS / rel
        out[rel] = "missing" if not p.exists() else ("ok" if sha256(p) == want else "different")
    for rel, info in man.get("external", {}).items():
        p = MODELS / rel
        out[rel] = ("missing (직접 받기)" if not p.exists()
                    else ("ok" if sha256(p) == info["sha256"] else "different"))
    return out


def fetch(man: dict) -> None:
    if not shutil.which("gh"):
        sys.exit("GitHub CLI(gh)가 없습니다. https://cli.github.com 에서 설치하고 `gh auth login`을 하세요.")
    todo = [rel for rel, s in status(man).items() if rel in man["files"] and s != "ok"]
    if not todo:
        print("받을 파일 없음 (전부 ok)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        for rel in todo:
            name = rel.replace("/", "-")
            r = subprocess.run(["gh", "release", "download", man["release"], "--repo", man["repo"],
                                "--pattern", name, "--dir", tmp, "--clobber"])
            if r.returncode:
                sys.exit(f"{name}: 내려받기 실패 (릴리스 {man['release']}, 로그인·권한 확인)")
            got = Path(tmp) / name
            if sha256(got) != man["files"][rel]:
                sys.exit(f"{rel}: 받은 파일의 해시가 weights.json과 다릅니다. 기존 파일은 건드리지 않았습니다.")
            (MODELS / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(got), MODELS / rel)
            print(f"받음: {rel}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "check"])
    a = ap.parse_args()
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if a.cmd == "fetch":
        fetch(man)
    for rel, s in status(man).items():
        print(f"{s:20s} {rel}")


if __name__ == "__main__":
    main()
