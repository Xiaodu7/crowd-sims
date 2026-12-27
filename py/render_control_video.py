"""Render a depth video of a replay, used to control a video model in ComfyUI.

The 3D replay viewer runs in a hidden browser. The script changes the viewer
only in memory: no file in js/ is modified.

Changes made to the airplane scene for the video:
- the cabin gets walls with windows, luggage bins, a ceiling and a back wall
- the camera is inside the cabin, below the ceiling
- people are made a little brighter than their true depth (--people-boost),
  because a seated person is almost as far away as the seat back
- the cabin is made narrower (--x-scale), because the seats of the simulation
  are about 1.2 m wide compared with the people. Motion along the aisle is
  not changed.

Needs: pip install playwright opencv-python numpy, Chrome, and ffmpeg.
Example: python py/render_control_video.py --out airplane_cabin_people
"""

import argparse
import base64
import functools
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent

# Added to the end of js/replay3d.js in memory.
API = """
function box(w, h, d, x, y, z, color) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d),
    new THREE.MeshStandardMaterial({ color, roughness: 0.8 }));
  m.position.set(x, y, z);
  environment.add(m);
  return m;
}
function addCabin({ half, height, zBack, zFront }) {
  const length = zFront - zBack, zMid = (zFront + zBack) / 2;
  box(2 * half + 2, 0.3, length, 0, height + 0.15, zMid, 0xe8e6e0);       // ceiling
  box(2 * half + 2, height, 0.4, 0, height / 2, zBack, 0xd8d4cc);         // back wall
  for (const s of [-1, 1]) {
    // Wall with window holes: below, above, and the pieces between windows.
    const low = 3.6, high = 5.2, pitch = 3.0, open = 1.1;
    box(0.4, low, length, s * (half + 0.2), low / 2, zMid, 0xe8e6e0);
    box(0.4, height - high, length, s * (half + 0.2), (height + high) / 2, zMid, 0xe8e6e0);
    for (let z = zBack; z < zFront; z += pitch) {
      box(0.4, high - low, pitch - open, s * (half + 0.2), (low + high) / 2, z, 0xe8e6e0);
    }
    box(0.1, height, length, s * (half + 0.7), height / 2, zMid, 0x9db4c8); // behind the windows
    // Luggage bins, one box every 6 units with a small gap.
    for (let z = zBack + 3; z < zFront; z += 6) {
      box(half * 0.42, 1.9, 5.8, s * (half - half * 0.21), height - 1.25, z, 0xf2f0ea);
    }
  }
}
window.__api = {
  ready: () => Boolean(tracks && people.length === tracks.agentCount && playing),
  setup(o) {
    speedSelect.value = '1';
    renderer.setPixelRatio(1);
    renderer.setSize(o.width, o.height);
    renderer.shadowMap.enabled = false;
    if (o.cabin) addCabin(o.cabin);
    camera.fov = o.fov; camera.near = o.near; camera.far = o.far;
    camera.aspect = o.width / o.height;
    camera.position.set(...o.position);
    camera.lookAt(...o.target);
    camera.updateProjectionMatrix();
  },
  pose(frame, dt) { framePosition = frame; playing = true; updateTrain(); updateBelts(); updatePeople(dt); },
  shot(depth, withPeople = true) {
    const shown = people.map((p) => p.person.root.visible);
    if (!withPeople) for (const p of people) p.person.root.visible = false;
    const bg = scene.background, fog = scene.fog;
    if (depth) {
      scene.background = new THREE.Color(0); scene.fog = null;
      scene.overrideMaterial = new THREE.MeshDepthMaterial();
    }
    renderer.render(scene, camera);
    const url = renderer.domElement.toDataURL('image/png');
    scene.overrideMaterial = null; scene.background = bg; scene.fog = fog;
    people.forEach((p, i) => { p.person.root.visible = shown[i]; });
    return url;
  },
};
"""


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def patch_viewer(text):
    text = text.replace("  requestAnimationFrame(animate);\n}", "}")
    text = text.replace("loadCatalog();\nanimate();", "loadCatalog();")
    return text + API


def patch_data(text, x_scale):
    old = "(px - replay.width / 2) / PX_PER_UNIT,"
    if old not in text:
        raise SystemExit("js/replay3d-data.js changed: toWorld() was not found")
    return text.replace(old, f"(px - replay.width / 2) / PX_PER_UNIT * {x_scale},")


def write_video(path, frames, pixel_format, fps):
    height, width = frames.shape[1:3]
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pixel_format,
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", path],
        stdin=subprocess.PIPE)
    encoder.communicate(frames.tobytes())
    if encoder.returncode:
        raise SystemExit("ffmpeg failed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default="airplane-following")
    p.add_argument("--count", type=int, default=102)
    p.add_argument("--start", type=float, default=15.0, help="simulated seconds")
    p.add_argument("--frames", type=int, default=121)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--size", type=int, nargs=2, default=[832, 480])
    p.add_argument("--x-scale", type=float, default=0.62)
    p.add_argument("--fov", type=float, default=55)
    p.add_argument("--position", type=float, nargs=3, default=[0, 8.9, 40])
    p.add_argument("--target", type=float, nargs=3, default=[0, 2.5, 22])
    p.add_argument("--people-boost", type=float, default=35,
                   help="grey levels added to people, so they stand out from the seats (0 = true depth)")
    p.add_argument("--no-cabin", action="store_true")
    p.add_argument("--only", type=int, nargs="*", help="render only these video frames (for a quick look)")
    p.add_argument("--three", help="folder of a local three package, if the CDN is blocked")
    p.add_argument("--out", default="control")
    a = p.parse_args()

    handler = functools.partial(QuietHandler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"

    options = {"width": a.size[0], "height": a.size[1], "fov": a.fov, "near": 3, "far": 110,
               "position": a.position, "target": a.target}
    if not a.no_cabin:
        options["cabin"] = {"half": 14 * a.x_scale, "height": 9.8, "zBack": -54, "zFront": 46}

    def decode(url):
        data = np.frombuffer(base64.b64decode(url.split(",")[1]), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": a.size[0], "height": a.size[1]})
        page.on("pageerror", lambda e: print("page error:", e))
        js = "application/javascript"
        page.route("**/js/replay3d.js", lambda r: r.fulfill(
            content_type=js, body=patch_viewer((ROOT / "js/replay3d.js").read_text())))
        page.route("**/js/replay3d-data.js", lambda r: r.fulfill(
            content_type=js, body=patch_data((ROOT / "js/replay3d-data.js").read_text(), a.x_scale)))
        if a.three:
            page.route("https://cdn.jsdelivr.net/npm/three@*/**", lambda r: r.fulfill(
                content_type=js, body=(Path(a.three) / r.request.url.split("/", 5)[5]).read_text()))
        page.goto(f"{base}/pages/replay3d.html?scene={a.scene}&count={a.count}&character=rocketbox")
        page.wait_for_function("window.__api && window.__api.ready()", timeout=300_000)
        page.evaluate("o => window.__api.setup(o)", options)

        replay_fps = 20  # all replays: 20 frames per second of real time
        step = replay_fps / a.fps
        first = a.start * replay_fps
        for i in range(-2 * a.fps, 0):  # two seconds of warm-up, so walking looks natural
            page.evaluate("([f, dt]) => window.__api.pose(f, dt)", [first + i * step, 1 / a.fps])

        color, depth, empty = [], [], []
        for i in range(a.frames):
            page.evaluate("([f, dt]) => window.__api.pose(f, dt)", [first + i * step, 1 / a.fps])
            if a.only is not None and i not in a.only:
                continue
            color.append(decode(page.evaluate("window.__api.shot(false)")))
            depth.append(decode(page.evaluate("window.__api.shot(true)"))[:, :, 0])
            empty.append(decode(page.evaluate("window.__api.shot(true, false)"))[:, :, 0])
        browser.close()
    server.shutdown()

    # Use the full grey range, with the same levels in every frame.
    stack = np.stack(depth)
    low, high = np.percentile(stack, [1, 99.5])
    table = (np.clip((np.arange(256) - low) / (high - low), 0, 1) ** 0.9 * 255).astype(np.uint8)
    # A pixel belongs to a person if it is closer than in the same view without people.
    person = stack.astype(np.int16) - np.stack(empty) > 0
    stack = np.clip(table[stack] + person * a.people_boost, 0, 255).astype(np.uint8)
    color = np.stack(color)
    if a.only is not None:
        for i, picture, grey in zip(a.only, color, stack):
            cv2.imwrite(f"{a.out}_color_{i:03d}.png", picture)
            cv2.imwrite(f"{a.out}_depth_{i:03d}.png", grey)
        return
    write_video(f"{a.out}_depth.mp4", stack, "gray", a.fps)  # for ComfyUI
    write_video(f"{a.out}_color.mp4", color, "bgr24", a.fps)  # only for comparison
    print(f"saved {a.out}_depth.mp4 and {a.out}_color.mp4")


if __name__ == "__main__":
    main()
