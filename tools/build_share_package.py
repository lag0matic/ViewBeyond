"""Build a Windows share ZIP from an explicit runtime allowlist."""
import argparse
import ast
from pathlib import Path
import json
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from viewbeyond.app_audio import CACHE, prompt_catalog
from viewbeyond.common import ROOT, config_hash, json_write
from viewbeyond.face_profile import FACE_NAMES, validate_profile
from viewbeyond.live_social import BROW_LOWER_MODEL
from viewbeyond.model_setup import STOCK_SHA256


BASELINE = 'baseline-v3-multifit'
EXPRESSION_MODELS = ('social-intent-model-v1', 'social-intent-model-v2-centered')
STOCK_MOUTH_SHA256 = STOCK_SHA256


def copy_runtime_sources(destination):
    source = ROOT / 'viewbeyond'
    output = destination / 'viewbeyond'
    output.mkdir()
    todo = ['__init__', 'desktop_app', 'share_launcher']
    seen = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        path = source / (name + '.py')
        shutil.copyfile(path, output / path.name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                if (source / (node.module + '.py')).is_file():
                    todo.append(node.module)


def copy_models(destination):
    output = destination / 'outputs' / BASELINE
    output.mkdir(parents=True)
    checkpoint = torch.load(ROOT/'outputs'/BASELINE/'model.pt', map_location='cpu', weights_only=True)
    torch.save({'state_dict': checkpoint['state_dict'],
                'model': {'architecture': checkpoint['model']['architecture']}}, output/'model.pt')
    baseline_hash = config_hash(output/'model.pt')
    json_write(output/'provenance.json', dict(checkpoint_sha256=baseline_hash,
        source_sha256={'model.py': config_hash(destination/'viewbeyond/model.py')}))
    for name in EXPRESSION_MODELS:
        source = ROOT/'outputs'/name
        output = destination/'outputs'/name
        output.mkdir()
        model = json.loads((source/'model.json').read_text())
        model.pop('quality', None)
        json_write(output/'model.json', model)
        json_write(output/'provenance.json', dict(
            baseline_checkpoint_sha256=baseline_hash, model_sha256=config_hash(output/'model.json'),
            source_sha256={module: config_hash(destination/'viewbeyond'/module)
                           for module in ('intent.py', 'intent_centered.py', 'closure.py', 'closure_features.py')}))

    candidate = json.loads(BROW_LOWER_MODEL.read_text(encoding='utf-8'))
    packaged_candidate = destination/BROW_LOWER_MODEL.relative_to(ROOT)
    packaged_candidate.parent.mkdir(parents=True)
    json_write(packaged_candidate, {key: candidate[key] for key in ('mean', 'scale', 'coefficient', 'intercept')})

    # Only the stock model is copied. All face settings are made from scratch.
    stock = ROOT/'data/face/profile-bigscreen/faceModel.onnx'
    if config_hash(stock) != STOCK_MOUTH_SHA256:
        raise ValueError('Expected the verified stock mouth model')
    output = destination/'data/face/profile-bigscreen'
    output.mkdir(parents=True)
    shutil.copyfile(stock, output/stock.name)
    profile = dict(version=1, model=stock.name, model_sha256=STOCK_MOUTH_SHA256, camera_address='',
        camera_transform=dict(Gamma=1., RotationRadians=0., UseRedChannel=False, UseHorizontalFlip=False,
                              UseVerticalFlip=False, Roi=dict(X=0, Y=0, Width=0, Height=0)),
        filter=dict(enabled=True, min_cutoff=.5, beta=3., derivative_cutoff=1.),
        calibration={name: dict(Lower=0., Upper=1., Min=0., Max=1.) for name in FACE_NAMES},
        output=dict(address='127.0.0.1', port=8888, prefix='', integrated_bridge=True))
    json_write(output/'profile.json', validate_profile(profile))


def copy_audio(destination):
    manifest = json.loads((CACHE/'manifest.json').read_text())
    target = destination/'data/app_audio'
    target.mkdir(parents=True)
    clips = {}
    for phrase in prompt_catalog():
        clip = manifest['clips'][phrase]
        source = CACHE / clip['file']
        if source.parent != CACHE or config_hash(source) != clip['sha256']:
            raise ValueError('Audio clip differs from the app manifest')
        shutil.copyfile(source, target/source.name)
        clips[phrase] = {key: clip[key] for key in ('file','duration_seconds','sha256')}
    json_write(target/'manifest.json', {**{key: manifest[key] for key in ('voice','speed','model')}, 'clips': clips})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New staging folder. A sibling ZIP is created.')
    parser.add_argument('--exe-dir', type=Path, help='PyInstaller one-folder Windows build containing ViewBeyond.exe.')
    parser.add_argument('--bridge-dir', required=True, type=Path, help='Self-contained Windows x64 bridge publish folder.')
    parser.add_argument('--stage-only', action='store_true', help='Prepare the clean payload for the installer without creating a ZIP.')
    args = parser.parse_args()
    if args.exe_dir and not (args.exe_dir/'ViewBeyond.exe').is_file():
        parser.error('--exe-dir must contain ViewBeyond.exe')
    if args.exe_dir and any((args.exe_dir/name).exists() for name in ('data','outputs','configs','bridge','SHARE-PACKAGE.json','BabbleConfig.json')):
        parser.error('Supply a clean PyInstaller dist folder. An installed tracking workspace can contain personal data.')
    if not all((args.bridge_dir/name).is_file() for name in ('ViewBeyond.Bridge.exe', 'coreclr.dll', 'hostfxr.dll')):
        parser.error('--bridge-dir must contain a self-contained bridge publish')
    destination = args.destination.resolve()
    archive = destination.with_suffix('.zip')
    if archive.exists():
        raise FileExistsError(archive)
    destination.mkdir(parents=True)
    copy_runtime_sources(destination)
    copy_models(destination)
    copy_audio(destination)
    shutil.copyfile(ROOT/'GETTING_STARTED.md', destination/'Getting Started.txt')
    trainer = Path('third_party/baballonia_face/finetune_personal_face_model.py')
    (destination/trainer.parent).mkdir(parents=True)
    shutil.copyfile(ROOT/trainer, destination/trainer)
    (destination/'configs').mkdir()
    shutil.copyfile(ROOT/'configs/capture.example.yaml', destination/'configs/capture.yaml')
    for file in (ROOT/'tools/share-package').iterdir():
        if file.name == 'README.md':
            setup = ('Extract the entire ZIP into a writable folder and open **ViewBeyond.exe**. '
                     'Keep the extracted files together. Python is included.' if args.exe_dir else
                     'Extract the entire ZIP into a writable folder. Install 64-bit Python 3.12 with Tkinter '
                     'and the Python launcher. Run **Setup ViewBeyond.cmd** once, then open **ViewBeyond.lnk** '
                     'or **Start ViewBeyond.cmd**.')
            launcher = 'ViewBeyond.exe' if args.exe_dir else 'Start ViewBeyond.cmd'
            if args.stage_only and args.exe_dir:
                setup = 'Open **ViewBeyond** from the Start menu.'
            guide = file.read_text(encoding='utf-8').replace('{{setup}}',setup).replace('{{launcher}}',launcher)
            (destination/file.name).write_text(guide,encoding='utf-8')
        elif not args.exe_dir or file.name == 'BabbleConfig.json':
            shutil.copyfile(file, destination/file.name)
    for name in ('ViewBeyond-icon.png', 'ViewBeyond-icon.svg'):
        shutil.copyfile(ROOT/name, destination/name)
    with Image.open(destination/'ViewBeyond-icon.png') as icon:
        icon.save(destination/'ViewBeyond.ico', sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    shutil.copyfile(ROOT/'third_party/baballonia_face/LICENSE.txt', destination/'Babble-LICENSE.txt')
    # Reject absolute references to the packaging user's home in first-party files.
    home = Path.home().as_posix().lower().encode()
    paths = sorted(path for path in destination.rglob('*') if path.is_file())
    for path in paths:
        data = path.read_bytes().lower().replace(b'\\', b'/')
        if home + b'/' in data or b'/data/sessions/' in data:
            raise ValueError(f'Private workspace data found in {path.relative_to(destination)}')
    if args.exe_dir:
        shutil.copytree(args.exe_dir,destination,dirs_exist_ok=True)
    bridge = destination/'bridge'
    source = ROOT/'bridge'
    pins = source/'runtime-sha256.json'
    for name, digest in json.loads(pins.read_text()).items():
        if config_hash(args.bridge_dir/name) != digest:
            raise ValueError(f'Unexpected bridge dependency: {name}')
    shutil.copytree(args.bridge_dir, bridge/'windows-x64', ignore=shutil.ignore_patterns('*.pdb'))
    shutil.copyfile(pins, bridge/pins.name)
    for name in ('Baballonia-LICENSE.txt', 'VRCFaceTracking-LICENSE.txt'):
        shutil.copyfile(source/name, bridge/name)
    shutil.copytree(source/'licenses/original', bridge/'licenses')
    shutil.copytree(source/'licenses/runtime', bridge/'licenses/runtime')
    (bridge/'NOTICE.txt').write_text(
        'ViewBeyond adapts the Baballonia OSC receiver and embedded VRCFaceTracking output. '
        'Changes include eye and pupil mappings, native face packets, and a portable bridge host. '
        'See the licenses and credits in this directory.\n', encoding='utf-8')
    paths = sorted(path for path in destination.rglob('*') if path.is_file())
    manifest = destination/'SHARE-PACKAGE.json'
    json_write(manifest, dict(format=1, reference_bigscreen_driver='0.108.2.bd9420-alpha',
        files={path.relative_to(destination).as_posix(): config_hash(path) for path in paths}))
    if args.stage_only:
        print(destination)
        return
    with ZipFile(archive, 'x', compression=ZIP_DEFLATED, compresslevel=6) as output:
        for path in [*paths, manifest]:
            output.write(path, Path(destination.name)/path.relative_to(destination))
    print(archive)


if __name__ == '__main__':
    main()
