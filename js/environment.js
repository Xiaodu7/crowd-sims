import * as THREE from 'three';
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { setupRenderer, setupBackground, addStage, addLights, showFps } from './theme.js';

export const LENGTH = 100;

let renderer, scene, camera;
const world = {
    x: LENGTH,
    z: LENGTH,
    pause: false,
    frame: 0,
    positions: {}
};

// The generic floor texture most scenes ask for. Those scenes get the shared
// grid floor from theme.js instead; a scene with its own picture (Shibuya's
// street photo) keeps it, laid on top of the shared floor.
const DEFAULT_FLOOR = "OIP.jpg";

export function createScene(map) {
    renderer = new THREE.WebGLRenderer({ antialias: true });
    setupRenderer(renderer);
    renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(renderer.domElement);

    scene = new THREE.Scene();
    setupBackground(scene, 400);

    camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 1, 1000);
    camera.position.set(-67.26, 54.07, -3.77);
    camera.rotation.order = 'YXZ';
    camera.rotation.y = -1.6267;
    camera.rotation.x = -0.46;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.addEventListener('change', render);
    controls.enablePan = false;
    controls.maxPolarAngle = Math.PI / 2;

    window.addEventListener('resize', () => {
        camera.aspect = window.innerWidth / window.innerHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });

    addLights(scene, { span: LENGTH });
    addStage(scene, { size: 400 });

    if (map && map !== DEFAULT_FLOOR) {
        const texture = new THREE.TextureLoader().load('../resources/' + map);
        texture.colorSpace = THREE.SRGBColorSpace;
        texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
        const picture = new THREE.Mesh(
            new THREE.PlaneGeometry(world.x, world.z),
            new THREE.MeshStandardMaterial({ map: texture, roughness: 0.9 }),
        );
        picture.receiveShadow = true;
        picture.rotation.order = 'YXZ';
        picture.rotation.y = -Math.PI / 2;
        picture.rotation.x = -Math.PI / 2;
        picture.position.y = 0.02;
        scene.add(picture);
    }

    showFps();
    return { renderer, scene, camera, world, controls };
}

function render() {
    renderer.render(scene, camera);
}