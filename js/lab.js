// The lab page (index.html): one menu for every scene, shown in a frame below.
//
// Each scene is still its own page in pages/; this file only decides which one
// the frame shows. The address remembers the choice (index.html#museum), so a
// link can open a given scene, and the People menu is passed to the scene as
// ?character=..., which every scene understands.

const GROUPS = [
  {
    title: 'Learned policy (behavioral cloning)',
    scenes: [
      { id: 'airplane-learned', name: 'Airplane (learned following)', page: 'pages/replay3d.html?scene=airplane-learned-following&count=102' },
      { id: 'airplane-learned-people', name: 'Airplane (learned from real people)', page: 'pages/replay3d.html?scene=airplane-learned-people&count=102' },
      { id: 'airplane-learned-luggage', name: 'Airplane with luggage (learned following)', page: 'pages/replay3d.html?scene=airplane-learned-following-luggage&count=102' },
      { id: 'airplane-learned-people-luggage', name: 'Airplane with luggage (learned from real people)', page: 'pages/replay3d.html?scene=airplane-learned-people-luggage&count=102' },
      { id: 'oval', name: 'Oval (real people and network)', page: 'pages/replay3d.html?scene=oval&count=20' },
      { id: 'flag', name: 'One network with a flag', page: 'pages/flag.html' },
      { id: 'airplane-learned-old', name: 'Airplane (earlier version)', page: 'pages/replay3d.html?scene=airplane&layout=3x3&count=24' },
      { id: 'queue-learned', name: 'Queue (learned following)', page: 'pages/replay3d.html?scene=queue-learned&count=15' },
      { id: 'queue-learned-people', name: 'Queue (learned from real people)', page: 'pages/replay3d.html?scene=queue-learned-people&count=15' },
      { id: 'queue-learned-old', name: 'Queue (earlier version)', page: 'pages/replay3d.html?scene=queue' },
    ],
  },
  {
    title: 'Rule-based simulation',
    scenes: [
      { id: 'airplane', name: 'Airplane', page: 'pages/airplane.html' },
      { id: 'museum', name: 'Art exhibit', page: 'pages/museum.html' },
      { id: 'performer', name: 'Performer', page: 'pages/performer.html' },
      { id: 'room', name: 'Escape room', page: 'pages/room.html' },
      { id: 'subway', name: 'Subway', page: 'pages/subway.html' },
      { id: 'walkway', name: 'Walkway', page: 'pages/walkway.html' },
      { id: 'shibuya', name: 'Shibuya crossing', page: 'pages/shibuya.html' },
      { id: 'experiments', name: 'Experiments', page: 'pages/experiments.html' },
    ],
  },
    {
    title: 'Improved rules',
    scenes: [
      { id: 'airplane-luggage', name: 'Airplane (with luggage)', page: 'pages/replay3d.html?scene=airplane-luggage&count=102' },
      { id: 'airplane-following', name: 'Airplane (no luggage)', page: 'pages/replay3d.html?scene=airplane-following&count=102' },
      { id: 'queue-following', name: 'Queue', page: 'pages/replay3d.html?scene=queue-following&count=15' },
      { id: 'subway-following', name: 'Subway (following)', page: 'pages/replay3d.html?scene=subway-following&count=88' },
      { id: 'subway-crowd', name: 'Subway (no following)', page: 'pages/replay3d.html?scene=subway-crowd&count=88' },
      { id: 'subway-rush', name: 'Subway (rush hour)', page: 'pages/replay3d.html?scene=subway-rush&count=136' },
      { id: 'walkway-following', name: 'Walkway', page: 'pages/replay3d.html?scene=walkway-following&count=75' },
    ],
  },
];
const ALL = GROUPS.flatMap((group) => group.scenes);

const menu = document.getElementById('menu');
const frame = document.getElementById('scene');
const people = document.getElementById('people');
const openLink = document.getElementById('open');
const buttons = new Map();

// Build the menu: a small heading per group, then one button per scene.
for (const group of GROUPS) {
  const heading = document.createElement('span');
  heading.className = 'group';
  heading.textContent = group.title;
  menu.append(heading);
  for (const scene of group.scenes) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = scene.name;
    button.addEventListener('click', () => { window.location.hash = scene.id; });
    menu.append(button);
    buttons.set(scene.id, button);
  }
}

function pageUrl(scene) {
  const url = new URL(scene.page, window.location.href);
  url.searchParams.set('character', people.value);
  return url.href;
}

function show() {
  const scene = ALL.find((s) => s.id === window.location.hash.slice(1)) ?? ALL[0];
  for (const [id, button] of buttons) button.classList.toggle('active', id === scene.id);
  const url = pageUrl(scene);
  if (frame.src !== url) frame.src = url;
  openLink.href = url;
  document.title = `${scene.name} · crowd-sims`;
}

// The People choice is kept between visits on this computer when possible.
try {
  const saved = localStorage.getItem('crowd-sims-people');
  if (saved) people.value = saved;
} catch { /* storage unavailable: use the default */ }
people.addEventListener('change', () => {
  try { localStorage.setItem('crowd-sims-people', people.value); } catch { /* ignore */ }
  show();
});

window.addEventListener('hashchange', show);
show();
