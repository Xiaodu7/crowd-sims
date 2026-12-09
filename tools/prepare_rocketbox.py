"""Copy Microsoft Rocketbox avatars and animations into resources/rocketbox/.

Rocketbox (https://github.com/microsoft/Microsoft-Rocketbox) is MIT licensed,
so unlike the Mixamo files these can be committed and published on GitHub
Pages. This script:

  * copies the chosen avatars' FBX files and the animations they need,
  * shrinks the 2048 px uncompressed TGA textures to 1024 px
    (JPG for colour / normal / specular maps, PNG for *_opacity_* maps,
    because those keep their transparency in the alpha channel),
  * copies the Rocketbox licence and writes manifest.json, which
    js/rocketbox.js reads to know what to load.

Usage, from the project folder:
    pip install pillow
    python tools/prepare_rocketbox.py /mnt/c/Users/Administrator/Downloads/Microsoft-Rocketbox

To add people, add folders to AVATARS and fetch them into the Rocketbox
clone first (git sparse-checkout add ...). The script tells you which
command to run when a file is missing.
"""

import json
import shutil
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is missing. Run:  pip install pillow")

# Avatars to use, as folders under Assets/Avatars/.
AVATARS = [
    "Adults/Female_Adult_01",
]

# One animation per state. {s} becomes "f" or "m" for female / male avatars.
# The folder part says which motion-extraction version to use:
#   static = in place, xy = walking moves forward, xyz = height also changes.
ANIMATIONS = {
    "sit": "static/{s}_sit_chair_idle_neutral_01",
    "standUp": "xyz/{s}_sit_stand_up_chair_01",
    "idle": "static/{s}_idle_neutral_01",
    "walk": "xy/{s}_walk_neutral_01",
}

TEXTURE_SIZE = 1024
PROJECT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT / "resources" / "rocketbox"


def need(path, source):
    """Stop with a helpful message if a file was not fetched from the clone."""
    if not path.exists():
        relative = path.relative_to(source).as_posix()
        sys.exit(
            f"Missing {relative}\n"
            "Fetch it in the Rocketbox clone first:\n"
            f'  cd {source} && git sparse-checkout add "{relative}"'
        )
    return path


def convert_texture(tga, output_dir):
    image = Image.open(tga)
    if image.width > TEXTURE_SIZE:
        image = image.resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.LANCZOS)
    if "opacity" in tga.stem.lower():
        target = output_dir / f"{tga.stem}.png"
        image.convert("RGBA").save(target, optimize=True)
    else:
        target = output_dir / f"{tga.stem}.jpg"
        image.convert("RGB").save(target, quality=85)
    return target


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    source = Path(sys.argv[1]).expanduser().resolve()
    assets = source / "Assets"

    (OUTPUT / "avatars").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "textures").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "animations").mkdir(parents=True, exist_ok=True)

    manifest = {"avatars": [], "animations": {}}
    sexes = set()
    for folder in AVATARS:
        name = Path(folder).name
        sex = "m" if name.lower().startswith("male") else "f"
        sexes.add(sex)
        fbx = need(assets / "Avatars" / folder / "Export" / f"{name}.fbx", source)
        shutil.copyfile(fbx, OUTPUT / "avatars" / fbx.name)
        textures = sorted((assets / "Avatars" / folder / "Textures").glob("*.tga"))
        if not textures:
            need(assets / "Avatars" / folder / "Textures" / "*.tga", source)
        for tga in textures:
            target = convert_texture(tga, OUTPUT / "textures")
            print(f"  {tga.name} -> {target.name} ({target.stat().st_size // 1024} KB)")
        manifest["avatars"].append({"name": name, "file": f"avatars/{fbx.name}", "sex": sex})
        print(f"avatar {name} ({'male' if sex == 'm' else 'female'})")

    for sex in sorted(sexes):
        manifest["animations"][sex] = {}
        for state, pattern in ANIMATIONS.items():
            version, clip = pattern.format(s=sex).split("/")
            fbx = need(assets / "Animations" / f"all_animations_max_motextr_{version}" / f"{clip}.max.fbx", source)
            shutil.copyfile(fbx, OUTPUT / "animations" / f"{clip}.fbx")
            manifest["animations"][sex][state] = f"animations/{clip}.fbx"
            print(f"animation {sex} {state}: {clip}")

    licence = source / "LICENSE.md"
    if licence.exists():
        shutil.copyfile(licence, OUTPUT / "LICENSE.md")
    else:
        print(f'WARNING: no LICENSE.md. Run:  cd {source} && git sparse-checkout add LICENSE.md')
    (OUTPUT / "README.md").write_text(
        "# Microsoft Rocketbox assets\n\n"
        "Avatars and animations from https://github.com/microsoft/Microsoft-Rocketbox,\n"
        "released under the MIT License (see LICENSE.md in this folder).\n"
        "Textures were resized to 1024 px by tools/prepare_rocketbox.py.\n",
        encoding="utf-8",
    )
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done: {OUTPUT.relative_to(PROJECT)}/manifest.json")


if __name__ == "__main__":
    main()
