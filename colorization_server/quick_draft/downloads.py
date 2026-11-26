"""Where drafts are saved: the Windows Downloads folder, a subfolder, never an overwrite."""
import os
import winreg
from itertools import count
from pathlib import Path

DOWNLOADS_GUID = "{374DE290-123F-4565-9164-39C4925E467B}"
_UNSAFE = '<>:"/\\|?*'


def downloads_folder() -> Path:
    """The user's real Downloads folder (it can be redirected), with a plain-home fallback."""
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows"
                            r"\CurrentVersion\Explorer\User Shell Folders") as key:
            value, _ = winreg.QueryValueEx(key, DOWNLOADS_GUID)
    except OSError:
        value = None
    return Path(os.path.expandvars(value) if value else Path.home() / "Downloads")


def target_folder(subfolder: str) -> Path:
    return downloads_folder() / subfolder


def draft_filename(stem: str, saturation: float) -> str:
    """``028-mcv2-s50.png`` at half saturation; plain ``028-mcv2.png`` at full."""
    tag = "-mcv2" if saturation >= 0.995 else f"-mcv2-s{round(saturation * 100)}"
    safe = "".join(ch for ch in stem if ch not in _UNSAFE).strip(" .")
    return f"{safe or 'page'}{tag}.png"


def save(data: bytes, stem: str, saturation: float, subfolder: str) -> Path:
    """Write into ``Downloads/subfolder``; a taken name gets `` (2)``, `` (3)`` ..."""
    folder = target_folder(subfolder)
    folder.mkdir(parents=True, exist_ok=True)
    name = draft_filename(stem, saturation)
    stem, ext = Path(name).stem, Path(name).suffix
    for n in count(1):
        path = folder / (name if n == 1 else f"{stem} ({n}){ext}")
        try:
            with open(path, "xb") as handle:  # "x" refuses an existing file
                handle.write(data)
            return path
        except FileExistsError:
            continue
