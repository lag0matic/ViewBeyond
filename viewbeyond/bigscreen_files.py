"""Discover verified Beyond eye runtimes and retain a local fallback for Steam updates."""
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import winreg

from .common import ROOT, config_hash


DRIVER_SHA256 = 'a7955bba504c3ecee2ea09485a63adfd70ba4fe1793340319d4f19f5263784c3'
MODEL_SHA256 = '0327ae4800af1d14d42c47f8a063ceb91a5ba48bde5d01b60c9cdab713fe7c11'
MODELS = {
    'et-generic-v6-dml.model': MODEL_SHA256,
    'et-generic-v6-cpu.model': '1b53d60870797a3bc5bf2a9adbdc603e03864db0648bf8862c8626e12cbbe8ac',
}
# Resource, signing and header changes are immaterial. Model loading only reads
# data from this reviewed x64 layout; require its code and read-only data at the same RVAs.
_SECTIONS = {
    b'.text': (0x1000, 1358763, 'a0c99025ecef6a4849842df60817876c117cd817be45e7094e1f4c2a0d40b835'),
    b'.rdata': (0x14d000, 550814, '7a8f82d296e4b03bb76fb177d59c40ede2901d7d67cc7bde4332caecefafbf21'),
}


def compatible_driver(exe):
    if config_hash(exe) == DRIVER_SHA256:
        return True
    import pefile
    try:
        with pefile.PE(str(exe), fast_load=True) as pe:
            if pe.FILE_HEADER.Machine != 0x8664 or pe.OPTIONAL_HEADER.Magic != 0x20b:
                return False
            # get_data uses the section covering an RVA. Reject overlapping
            # ranges as well as duplicate section names.
            end = 0
            seen = {}
            for section in sorted(pe.sections, key=lambda s: s.VirtualAddress):
                if section.VirtualAddress < end:
                    return False
                end = section.VirtualAddress + max(section.Misc_VirtualSize, section.SizeOfRawData)
                name = section.Name.rstrip(b'\0')
                if name in _SECTIONS:
                    if name in seen:
                        return False
                    seen[name] = (section.VirtualAddress, section.Misc_VirtualSize,
                                  hashlib.sha256(section.get_data()).hexdigest())
            return seen == _SECTIONS
    except (pefile.PEFormatError, ValueError):
        return False


def driver_files(folder):
    folder = Path(folder)
    exe = folder / 'BeyondHID.exe'
    if not exe.is_file():
        raise ValueError(f'BeyondHID.exe is missing from {folder}.')
    if not compatible_driver(exe):
        raise ValueError(f'This Beyond driver has an unverified eye runtime ({folder}).')
    for name, expected in MODELS.items():
        for model in sorted(folder.rglob(name)):
            if model.is_file() and config_hash(model) == expected:
                return exe, model
    raise ValueError(f'No verified generic v6 eye model in {folder}. Install the eye tracking add-on in Beyond Utility.')


def steam_candidates():
    roots = [Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'Steam']
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam') as key:
            roots.insert(0, Path(winreg.QueryValueEx(key, 'SteamPath')[0]))
    except OSError:
        pass
    libraries = list(roots)
    for root in roots:
        index = root / 'steamapps/libraryfolders.vdf'
        try:
            content = index.read_text(encoding='utf-8-sig')
        except (OSError, UnicodeError):
            continue
        libraries.extend(Path(p.replace('\\\\', '\\')) for p in re.findall(r'"path"\s*"([^"]+)"', content))
    return [library/'steamapps/common/Bigscreen Beyond Driver/bin' for library in dict.fromkeys(libraries)]


def remember_runtime(exe, model, root):
    folder = root/'data/bigscreen-runtime'/model.stem
    folder.mkdir(parents=True, exist_ok=True)
    for source in (exe, model):
        dest = folder/source.name
        expected = MODELS[model.name] if source == model else config_hash(exe)
        if dest.is_file() and config_hash(dest) == expected:
            continue
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
            temporary = Path(temp.name)
        try:
            shutil.copyfile(source, temporary)
            if config_hash(temporary) != expected or (source == exe and not compatible_driver(temporary)):
                raise OSError('The Beyond runtime changed while being copied. Retry after Steam finishes updating.')
            os.replace(temporary, dest)
        finally:
            temporary.unlink(missing_ok=True)


def remember_folder(folder, root):
    exe, model = driver_files(folder)
    remember_runtime(exe, model, root)
    hint = root/'data/bigscreen-runtime/driver-folder.txt'
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=hint.parent, delete=False) as out:
        temporary = Path(out.name)
        out.write(str(Path(folder).resolve()))
    try:
        os.replace(temporary, hint)
    finally:
        temporary.unlink(missing_ok=True)


def find_driver(override=None, *, root=None, remember=False):
    root = Path(root) if root is not None else ROOT
    cache = root/'data/bigscreen-runtime'
    candidates = [Path(override)] if override else steam_candidates()
    if not override:
        try:
            saved = Path((cache/'driver-folder.txt').read_text(encoding='utf-8').strip())
            if saved.is_absolute():
                candidates.insert(0, saved)
        except (OSError, UnicodeError):
            pass
    failures = []
    for folder in candidates:
        if not override and not (folder/'BeyondHID.exe').is_file():
            continue
        try:
            exe, model = driver_files(folder)
        except (ValueError, OSError) as exc:
            failures.append(str(exc))
            continue
        if remember:
            try:
                remember_runtime(exe, model, root)
            except OSError:
                pass  # A read-only source checkout can still use a valid Steam installation.
        return folder
    if not override:
        for name in MODELS:
            folder = cache/Path(name).stem
            if folder.is_dir():
                try:
                    driver_files(folder)
                    return folder
                except (ValueError, OSError) as exc:
                    failures.append(str(exc))
    raise ValueError('\n'.join(dict.fromkeys(failures)) or
                     'Beyond Utility was not found. Install it through Steam or choose its driver folder.')
