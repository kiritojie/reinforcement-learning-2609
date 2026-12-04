"""从保留的原始档案中准备游戏 DLL，不加载其中的训练代码。"""

import hashlib
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "references" / "qwop" / "upstream-snapshot.zip"
GAME_DIR = ROOT / ".runtime" / "game"
DLL_PATH = GAME_DIR / "running_physics.dll"
ARCHIVE_SHA256 = "52bee1daf007c65a35c451989ed8ff9d75158665f8412539d565373b423bcc74"
SOURCE_COMMIT = "a8b29747c03e297f115975f60b8ba11157a1634f"


def prepare_game():
    if not ARCHIVE.is_file():
        raise FileNotFoundError("缺少 references/qwop/upstream-snapshot.zip，请使用完整项目包。")
    actual_hash = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    if actual_hash != ARCHIVE_SHA256:
        raise ValueError("原始游戏档案的校验值不符，请重新取得完整项目包。")

    GAME_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        # 按已知文件名读取，不解压、运行原项目的 Python 或 C++ 源码。
        for name in ("running_physics.dll", "running_physics.LICENSE.txt"):
            content = archive.read("upstream/bin/" + name)
            target = GAME_DIR / name
            if not target.is_file() or target.read_bytes() != content:
                target.write_bytes(content)
    return DLL_PATH
