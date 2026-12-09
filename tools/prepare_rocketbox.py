"""Copy Microsoft Rocketbox avatars and animations into resources/rocketbox/.

Rocketbox (https://github.com/microsoft/Microsoft-Rocketbox) is MIT licensed,
so unlike the Mixamo files these can be committed and published on GitHub
Pages. This script:

  * picks the avatars: the AVATARS list below, or a random selection with
    --random (half women, half men; the same --seed gives the same people),
  * downloads just the files it needs from a sparse clone of the Rocketbox
    repository (git sparse-checkout add), so the whole multi-GB repository
    never has to be fetched,
  * copies the avatars' FBX files and the animations they need,
  * shrinks the 2048 px uncompressed TGA textures to 1024 px
    (JPG for colour / normal / specular maps, PNG for *_opacity_* maps,
    because those keep their transparency in the alpha channel),
  * copies the Rocketbox licence and writes manifest.json, which
    js/rocketbox.js reads to know what to load.

The Rocketbox clone is made once with:
    git clone --filter=blob:none --no-checkout https://github.com/microsoft/Microsoft-Rocketbox.git
    cd Microsoft-Rocketbox && git sparse-checkout set --no-cone LICENSE.md && git checkout

Usage, from the project folder:
    pip install pillow
    python tools/prepare_rocketbox.py PATH/TO/Microsoft-Rocketbox
    python tools/prepare_rocketbox.py PATH/TO/Microsoft-Rocketbox --random 8 --seed 1
"""

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is missing. Run:  pip install pillow")

# Avatars to use when --random is not given, as folders under Assets/Avatars/.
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


def sex_of(folder):
    return "m" if Path(folder).name.lower().startswith("male") else "f"


def avatar_files(folder):
    name = Path(folder).name
    return [f"Assets/Avatars/{folder}/Export/{name}.fbx", f"Assets/Avatars/{folder}/Textures/*.tga"]


def animation_file(sex, state):
    version, clip = ANIMATIONS[state].format(s=sex).split("/")
    return f"Assets/Animations/all_animations_max_motextr_{version}/{clip}.max.fbx"


def git(source, *args):
    result = subprocess.run(["git", "-C", str(source), *args], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{result.stderr}")
    return result.stdout


def fetch(source, patterns):
    """Download files from the sparse Rocketbox clone (no-op if not a git clone)."""
    if not (source / ".git").exists():
        return
    print(f"Fetching {len(patterns)} file pattern(s) from the Rocketbox clone…")
    git(source, "sparse-checkout", "add", *patterns)


def random_avatars(source, group, count, seed):
    """Pick `count` avatars from Assets/Avatars/<group>, half women and half men."""
    listing = git(source, "ls-tree", "-d", "--name-only", "HEAD", f"Assets/Avatars/{group}/")
    names = sorted(Path(line).name for line in listing.split())
    women = [n for n in names if sex_of(n) == "f"]
    men = [n for n in names if sex_of(n) == "m"]
    rng = random.Random(seed)
    n_men = min(count // 2, len(men))
    n_women = min(count - n_men, len(women))
    picked = sorted(rng.sample(women, n_women)) + sorted(rng.sample(men, n_men))
    print(f"Randomly picked (seed {seed}): {', '.join(picked)}")
    return [f"{group}/{name}" for name in picked]


def need(path, source):
    """Stop with a helpful message if a file is still missing."""
    if not path.exists():
        relative = path.relative_to(source).as_posix()
        sys.exit(
            f"Missing {relative}\n"
            "Check the name, or fetch it in the Rocketbox clone:\n"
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="folder of the Rocketbox clone")
    parser.add_argument("--random", type=int, metavar="N", help="pick N random avatars instead of AVATARS")
    parser.add_argument("--seed", type=int, default=1, help="random seed for --random (default 1)")
    parser.add_argument("--group", default="Adults", help="folder under Assets/Avatars to pick from (default Adults)")
    args = parser.parse_args()

    source = Path(args.source).expanduser().resolve()
    assets = source / "Assets"
    avatars = random_avatars(source, args.group, args.random, args.seed) if args.random else AVATARS
    sexes = sorted({sex_of(folder) for folder in avatars})

    # Download everything this run needs (already present files are skipped by git).
    patterns = ["LICENSE.md"]
    for folder in avatars:
        patterns += avatar_files(folder)
    for sex in sexes:
        patterns += [animation_file(sex, state) for state in ANIMATIONS]
    fetch(source, patterns)

    # Start from empty folders so avatars from an earlier run do not linger.
    for sub in ("avatars", "textures", "animations"):
        shutil.rmtree(OUTPUT / sub, ignore_errors=True)
        (OUTPUT / sub).mkdir(parents=True)

    manifest = {"avatars": [], "animations": {}}
    for folder in avatars:
        name = Path(folder).name
        sex = sex_of(folder)
        fbx = need(assets / "Avatars" / folder / "Export" / f"{name}.fbx", source)
        shutil.copyfile(fbx, OUTPUT / "avatars" / fbx.name)
        textures = sorted((assets / "Avatars" / folder / "Textures").glob("*.tga"))
        if not textures:
            need(assets / "Avatars" / folder / "Textures" / "*.tga", source)
        size = fbx.stat().st_size
        for tga in textures:
            size += convert_texture(tga, OUTPUT / "textures").stat().st_size
        manifest["avatars"].append({"name": name, "file": f"avatars/{fbx.name}", "sex": sex})
        print(f"avatar {name} ({'male' if sex == 'm' else 'female'}, {size / 1e6:.1f} MB)")

    for sex in sexes:
        manifest["animations"][sex] = {}
        for state in ANIMATIONS:
            fbx = need(source / animation_file(sex, state), source)
            clip = fbx.name.removesuffix(".max.fbx")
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
    total = sum(f.stat().st_size for f in OUTPUT.rglob("*") if f.is_file())
    print(f"Done: {len(avatars)} avatars, {total / 1e6:.1f} MB in {OUTPUT.relative_to(PROJECT)}/")


if __name__ == "__main__":
    main()
