// node tools/import_hd_beds.mjs [path/to/berkeleytime] from the Yashbot root.
// Uses the Unit triple at b77386325 with its installed Three.js and Yashbot's
// measured footprints. Runtime uses only the resulting archive.
import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gzipSync } from 'node:zlib';

const source = resolve(process.argv[2] ?? '../berkeleytime');
const dir = source + '/apps/frontend/src/app/Dorms/rooms/unit-triple';
const THREE = await import(source + '/node_modules/three/build/three.module.js');
const H = await import(dir + '/../helpers.js');
const spec = await import(dir + '/spec.js');
const { finishSurfaces } = await import(dir + '/finishes.js');
const { buildBed } = await import(dir + '/modules/bed.js');
const { buildTaskChair } = await import(dir + '/modules/study.js');
const { mergeVertices } = await import(source + '/node_modules/three/examples/jsm/utils/BufferGeometryUtils.js');

const layout = JSON.parse(execFileSync('.venv/bin/python', ['-c', `
import json
from yashbot.rooms.yash_room_common import LOFT, BUNK
print(json.dumps(dict(loft=LOFT, bunk=BUNK)))
`]));
const { textures } = JSON.parse(readFileSync('assets/yash_room_photos/manifest.json'));
const mats = Object.fromEntries(Object.keys(spec.COLORS).map(name =>
  [name, new THREE.MeshStandardMaterial({ name })]));
mats.wood.map = new THREE.Texture(); // enable EECS Time's per-board grain mapping
const parts = { beds: {}, chair: {}, fan: {} };

// Keep each object separate. Join only same-finish details on that part,
// e.g. a pillow's two panels and piping or one end frame's recessed pins.
function append(mesh, name, material, collision = false, include = () => true, repeat = [1, 1]) {
  const group = name.startsWith('chair_') ? parts.chair : name.startsWith('woozoo_') ? parts.fan : parts.beds;
  const part = group[name] ??= { material, collision, v: [], n: [], uv: [], f: [] };
  const g = mesh.geometry.index ? mesh.geometry.clone() : mergeVertices(mesh.geometry);
  g.applyMatrix4(mesh.matrixWorld);
  const { position, normal, uv } = g.attributes;
  const reflected = mesh.matrixWorld.determinant() < 0;
  const map = new Map();
  function add(i) {
    if (!map.has(i)) {
      map.set(i, part.v.length / 3);
      part.v.push(position.getX(i), position.getY(i), position.getZ(i));
      part.n.push(normal.getX(i), normal.getY(i), normal.getZ(i));
      part.uv.push(uv.getX(i) * repeat[0], 1 - uv.getY(i) * repeat[1]);
    }
    part.f.push(map.get(i));
  }
  const faces = g.index.array;
  for (let j = 0; j < faces.length; j += 3) {
    const a = faces[j], b = faces[j + 1], c = faces[j + 2];
    if (!include(a, b, c)) continue;
    add(a);
    add(reflected ? c : b);
    add(reflected ? b : c);
  }
}

// The three circulators share one local assembly. +y is the air outlet, +z up.
const { PI, sin, cos, sqrt } = Math;
const turn = 2 * PI;
const tube = (points, radius, divisions, closed = false) => new THREE.TubeGeometry(
  new THREE.CatmullRomCurve3(points.map(p => new THREE.Vector3(...p)), closed), divisions, radius, 6, closed);
function lathe(points) {
  const geometry = new THREE.LatheGeometry(points.map(p => new THREE.Vector2(...p)), 72);
  // At each pole only one triangle per meridian has nonzero area.
  const faces = geometry.index.array, valid = [];
  for (let i = 0; i < faces.length; i += 3) {
    const tri = faces.subarray(i, i+3);
    if (tri.filter(j => points[j % points.length][0] === 0).length < 2) valid.push(...tri);
  }
  return geometry.setIndex(valid);
}
const disc = (radius, depth) => new THREE.CylinderGeometry(radius, radius, depth, radius < .01 ? 16 : 48);
const ring = (radius, thickness) => new THREE.TorusGeometry(radius, thickness, 6, radius < .01 ? 20 : 72);
function woozoo() {
  const white = 'yr_fan', dark = 'yr_charcoal';
  const part = (key, geometry, material = white) =>
    append(new THREE.Mesh(geometry), 'woozoo_' + key, material);
  const height = 0.196;
  const head = (key, geometry, material) => part(key, geometry.translate(0, 0, height), material);

  // Rounded foot with a recessed switch bank just ahead of the swivel collar.
  part('base', lathe([[0, 0], [.078, 0], [.088, .002], [.096, .006], [.100, .011],
    [.101, .015], [.100, .018], [.094, .021], [.078, .023], [.056, .024], [0, .024]]).rotateX(PI / 2));
  part('base_trim', ring(.1007, .00062).translate(0, 0, .013), 'yr_heater_slot');
  for (let i = -2; i <= 2; i++) {
    const x = sin(.265*i) * .078, y = cos(.265*i) * .078;
    part('controls', disc(.008, .0013).rotateX(PI/2).translate(x, y, .0233), 'yr_liner');
    part('symbols', ring(.008, .00035).translate(x, y, .02377), 'yr_heater_slot');
    if (i === 0) {
      part('symbols', new THREE.TorusGeometry(.0034, .00052, 5, 22, 5.15)
        .rotateZ(-1).translate(x, y, .0241), dark);
      part('symbols', disc(.00055, .004).translate(x, y-.0024, .0241), dark);
    } else {
      for (let k = -1; k <= 1; k++) {
        part('symbols', disc(.00059, .006 - .001*k*i).translate(x + k*.0019, y, .0241), dark);
      }
    }
    part(i === 0 ? 'power' : 'indicators', disc(.0013, .001).rotateX(PI/2).translate(x*.84, y*.84, .024),
      i === 0 ? 'yr_teal' : 'yr_heater_slot');
  }
  part('joint', disc(.056, .003).rotateX(PI/2).translate(0, 0, .025), 'yr_heater_slot');
  part('pedestal', lathe([[0, .026], [.057, .026], [.056, .029], [.053, .034], [.051, .046],
    [.051, .091], [.050, .096], [.048, .097], [.045, .096], [.04, .088], [0, .082]]).rotateX(PI/2));
  // The spherical housing is hollow. A thin inner lip and joint lines catch
  // highlights at the edges of both removable grilles.
  const r = .113, radius = y => sqrt(r*r - y*y);
  const band = Array.from({length: 17}, (_, i) => -.022 + .005*i);
  const shell = [...band.map(y => [radius(y), y]), ...band.reverse().map(y => [radius(y)-.004, y])];
  head('housing', lathe([...shell, shell[0]]));
  for (const y of [-.022, .058]) {
    head('housing', ring(radius(y)-.0015, .0022).rotateX(PI/2).translate(0, y, 0));
  }
  head('joint_line', ring(radius(-.017), .00055).rotateX(PI/2).translate(0, -.017, 0), 'yr_heater_slot');
  const arc = (a, y, radius) => [cos(a)*radius, y, sin(a)*radius];
  // Bowed radial intake ribs terminate at the motor casing.
  for (let i = 0; i < 64; i++) {
    const points = [-.022, -.044, -.061, -.08, -.092, -.102, -.1075]
      .map(y => arc(turn*i/64, y, radius(y) - .001));
    head('intake', tube(points, .00125, 9));
  }
  for (const y of [-.042, -.065, -.083, -.098, -.1075]) {
    head('intake', ring(radius(y)-.001, .0017).rotateX(PI/2).translate(0, y, 0));
  }
  head('motor', lathe([[0, -.109], [.031, -.109], [.035, -.107], [.036, -.104],
    [.035, -.079], [.028, -.071], [.024, -.066], [.021, -.026], [0, -.024]]));
  head('axle', disc(.012, .039).translate(0, -.014, 0), 'yr_brushed');
  // Three pitched, swept blades. The front and back faces meet at a
  // tapered edge, with a different pitch angle at the root and the tip.
  for (let k = 0; k < 3; k++) {
    const blade = new THREE.SphereGeometry(1, 36, 20);
    const p = blade.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const t = .5 * (1 + p.getY(i)), chord = p.getX(i);
      const a = turn*k/3 + .54*t*t + chord * (.53 + .13*t);
      const y = .012 + .003*p.getZ(i) + (.034-.016*t)*chord + .009*chord*chord;
      p.setXYZ(i, ...arc(a, y, .012 + .092*t));
    }
    blade.computeVertexNormals();
    head('rotor', blade, 'yr_closer');
  }
  head('rotor', lathe([[0, -.012], [.025, -.012], [.028, .014], [.026, .027],
    [.022, .033], [.012, .036], [0, .036]]), 'yr_closer');
  // Spiral outlet vanes form a second dome, with visible gaps to the impeller.
  for (let i = 0; i < 44; i++) {
    const points = Array.from({length: 10}, (_, j) => {
      const t = j/9, rad = .019 + .078*t;
      return arc(turn*i/44 + .62*t + .15*t*t, sqrt(.112**2 - rad*rad), rad);
    });
    head('outlet', tube(points, .0012, 12), dark);
  }
  for (const rad of [.02, .051, .076, .095]) {
    head('outlet', ring(rad, .00155).rotateX(PI/2).translate(0, sqrt(.112**2-rad*rad), 0), dark);
  }
  head('badge', disc(.021, .006).translate(0, .109, 0), 'yr_shadow');
  head('badge_rim', ring(.0202, .00065).rotateX(PI/2).translate(0, .112, 0), 'yr_brushed');
  // Raised brand lettering, readable on the window-desk close-up.
  const glyphs = {W: [[0,1],[.2,0],[.5,.72],[.8,0],[1,1]], Z: [[0,1],[1,1],[0,0],[1,0]]};
  [...'WOOZOO'].forEach((letter, i) => {
    const x = (.5*5-i)*.005;
    const g = letter === 'O' ? new THREE.TorusGeometry(.00194, .00032, 5, 16).rotateX(PI/2).translate(x, .1124, 0)
      : tube(glyphs[letter].map(([u,v]) => [x+(.5-u)*.004, .1124, (v-.5)*.004]), .00032, 14);
    head('wordmark', g);
  });
}
woozoo();

function bedding(group, style) {
  const [sheet, quilt, back, front] = group.children;
  const key = style === 'loft' ? style : 'bunk_' + style;
  const sheetMat = style === 'loft' ? 'yr_sheet_loft' : 'yr_sheet_gray';
  append(sheet, key + '_mattress', sheetMat, true);
  for (const [name, pillow] of [['sham', back], ['pillow', front]]) {
    const fabric = name === 'sham' ? (style === 'loft' ? 'yr_pillow' : sheetMat) : 'yr_white_cloth';
    pillow.children.forEach(mesh => append(mesh, key + '_' + name, fabric, true));
  }

  // The walkthrough shows the quilts bunched towards the middle. Keep
  // the source hem and pillow area in contact with the mattress.
  const grid = quilt.geometry.attributes.position;
  const lift = { loft: 0.09, upper: 0.14, lower: 0.05 }[style];
  for (let i = 0; i < grid.count; i++) {
    const x = grid.getX(i), y = grid.getY(i), z = grid.getZ(i);
    const envelope = Math.exp(-(((x - 1.25) / 0.56) ** 2 + ((z - 0.52) / 0.4) ** 2));
    const waves = Math.sin(14 * x - 2 * z + 2 * Math.sin(6 * z)) + 0.41 * Math.cos(23 * z + 8 * x);
    const rise = lift * envelope * (1 + 0.56 * waves) * THREE.MathUtils.smoothstep(y, 0.1, 0.2);
    grid.setY(i, y + rise);
  }
  quilt.geometry.computeVertexNormals();

  // The renderer colors each column of the drape with a different yarn.
  // Split the same triangles at its seams so MuJoCo can use the real
  // comforter photos, keeping the folded cuff and narrow woven stripes.
  const cols = quilt.geometry.parameters.widthSegments;
  if (cols !== 112) throw Error('Update duvet seam locations for the new cloth grid');
  const cuff = style === 'loft' ? 12 : 9;
  const fold = style === 'loft' ? 84 : 79;
  function section(a, b, c) {
    const u = Math.min(...[a, b, c].map(i => i % (cols + 1)));
    if (u <= cuff) return 'cuff';
    if (u < fold || u > 108) return 'duvet';
    return [87, 90, 104].includes(u) ? 'bands' : 'throw';
  }
  const pattern = 'bedding_' + key;
  const scale = textures[pattern].size_m.map(m => 0.22 / m);
  const blanket = style === 'loft' ? 'yr_white_cloth' : 'yr_blanket_navy';
  for (const [name, mat] of Object.entries({
    duvet: 'yr_' + pattern, cuff: 'yr_white_cloth', bands: style === 'lower' ? blanket : 'yr_cream', throw: blanket,
  })) {
    append(quilt, key + '_' + name, mat, false, (...tri) => section(...tri) === name, scale);
  }
}

// Sample an actual cloth panel, including its relief, before the room is
// serialized. Winding is explicit because MuJoCo culls the inner surfaces.
function surface(cols, rows, point, inside = false) {
  const geo = new THREE.PlaneGeometry(1, 1, cols, rows);
  const p = geo.attributes.position, faces = geo.index.array;
  for (let i=0; i<p.count; i++) p.setXYZ(i, ...point((i%(cols+1))/cols, Math.floor(i/(cols+1))/rows));
  if (!inside) {
    for (let i=0; i<faces.length; i+=3) [faces[i], faces[i+1]] = [faces[i+1], faces[i]];
  }
  geo.computeVertexNormals();
  return geo;
}

function organizer(caddy, add, loft) {
  const fabric = loft ? 'yr_gray_cloth' : 'yr_charcoal';
  const tape = loft ? 'yr_sheet_gray' : 'yr_black_cloth';
  const piece = (geo, label, mat) => add(caddy, geo, 'caddy' + label, mat);
  // The lower gusset draws in, while the loaded sides bow out midway.
  // Vary the tension between the two straps, leaving a stiffer turned hem.
  function bag(a, t, inset = 0) {
    const u=cos(a), v=sin(a);
    const rim = Math.pow(u**6 + v**6, -1/6);
    const crease = .004*sin(19*a + 7*t) + .002*cos(31*a - 11*t) + .003*sin(5*a + 25*t);
    const pressure = .008*sin(PI*t) + crease*sin(PI*t)**.6 - inset;
    const x = .146 + u*(rim*(.069+.013*t)+pressure);
    const y = v*(rim*(.153+.022*t)+pressure);
    const z = -.242 + t*.190 + u*.008*(t-1) - (.012+.008*u)*(1-v*v) + .004*sin(6*a-1.5*t);
    return [x, y, z];
  }
  piece(surface(100,24,(u,v)=>bag(turn*u,v)), '', fabric);
  piece(surface(100,24,(u,v)=>bag(turn*u,v,.002), true), '_lining','yr_sheet_gray');
  for (const side of [-1,1]) {
    const floor = new THREE.CircleGeometry(1,100);
    floor.attributes.position.setXYZ(0,.146,0,-.255+side*.001);
    for (let i=0; i<=100; i++) floor.attributes.position.setXYZ(i+1,...bag(side*turn*i/100,0));
    floor.computeVertexNormals();
    if (side > 0) piece(floor, '_lining','yr_sheet_gray');
    else piece(floor,'',fabric);
  }
  function welting(at, size) {
    const curve = Array.from({length:96}, (_,i)=>bag(turn*i/96,at,-.0008));
    piece(tube(curve,size,104,true), '_binding',tape);
  }
  welting(0,.002);
  welting(1,.0038);
  piece(surface(100,3,(u,v)=>bag(turn*u,.922+.078*v,-.001)), '_binding',tape);
  // The outer pockets have individual gussets, hems and seams. Their
  // mouths pull away from the bag, especially around the yellow slip.
  const slots = loft ? 3 : 2;
  for (let i=0; i<slots; i++) {
    function pocket(u,v) {
      const a = Math.atan((i+u)*2/slots-1);
      const sag = sin(u*PI);
      const p = bag(a,.035+v*(.66-.09*sag));
      p[0] += .002 + sag*(.014+.025*v+.003*sin(14*u+2*v))*Math.min(1, v*4);
      return p;
    }
    piece(surface(24,20,pocket), '_pockets', fabric);
    piece(surface(24,20,pocket,true), '_pockets', fabric);
    piece(tube(Array.from({length:24}, (_,k)=>pocket(k/23,1)), .0019,26), '_binding',tape);
    piece(tube(Array.from({length:18}, (_,k)=>pocket(0,k/17)), .0016,20), '_binding',tape);
  }
  // Stitch the webbing and hook wires over the 32 mm rail. Both hook
  // bends are tangent to its top and extend down behind it.
  for (const side of [-1,1]) {
    const y = .093*side;
    const wire = [[-.021,y,-.055],[-.021,y,-.008],[-.016,y,.002],[0,y,.002],
      [.022,y,.002],[.041,y,-.006],[.061,y,-.038],[.084,y,-.071]];
    piece(tube(wire,.0023,32),'_hooks',loft?'yr_chrome':'yr_black_matte');
    const path = new THREE.CatmullRomCurve3(wire.map(([x,,z])=>new THREE.Vector3(x,.127*side,z)));
    function strap(u,v) {
      const p=path.getPoint(v);
      return [p.x, p.y+.019*(u-.5), p.z];
    }
    piece(surface(4,26,strap), '_binding',tape);
    piece(surface(4,26,strap,true), '_binding',tape);
  }
  if (loft) {
    // Turquoise packet with a leaf print peeking out of the pale organizer.
    const pack = new THREE.Group();
    // The lower corner rests in the gusset, leaving the print visible
    // over the front edge even when viewed from just below the rail.
    pack.position.set(.144,.003,-.147);
    pack.rotation.set(.112,.11,-.058);
    caddy.add(pack);
    add(pack,H.box(THREE,mats.wood,.09,.235,.19,{r:.011}).geometry,'caddy_packet','yr_teal',true);
    for (let i=0; i<7; i++) {
      const petal = new THREE.SphereGeometry(1,10,6).scale(.010,.026,.0018)
        .rotateZ(.7*sin(2*i)).translate(.019*cos(2*i),.027*i-.083,.095);
      add(pack,petal,'caddy_print','yr_white_cloth');
    }
  } else {
    const note = (u,v) => [.241 + .01*sin(PI*v), .024 + .059*u + .02*v,
      -.184 + .142*v - .033*v**9 + .005*cos(3*u)];
    piece(surface(8,20,note), '_slip','yr_mustard');
    piece(surface(8,20,note,true), '_slip','yr_mustard');
    const wire = [[.115,-.06,-.219],[.104,-.13,-.11],[.095,-.144,-.039],
      [.167,-.147,-.014],[.233,-.122,-.053],[.248,-.104,-.132]];
    piece(tube(wire,.0018,28),'_cable','yr_black_matte');
  }
}

// These rail accessories are particular to the filmed room (32–34s, 51–55s).
function accessories(kind, room) {
  const loft = kind === 'loft', sign = loft ? 1 : -1;
  const rail = (loft ? room.x1 : room.x0) - 0.025 * sign;
  function add(group, geo, name, mat, collide = false) {
    const mesh = new THREE.Mesh(geo);
    group.add(mesh);
    mesh.updateWorldMatrix(true, false);
    append(mesh, kind + '_' + name, mat, collide);
  }
  // The actual 32 mm wide guard rail carries an aftermarket circular
  // shelf. A padded saddle spans the top, a threaded shoe grips the side.
  const clamp = new THREE.Group();
  clamp.position.set(rail, room.y0 + .222, room.rail);
  clamp.scale.x = sign;
  const saddle = loft ? 'yr_fan' : 'yr_black_matte';
  const plate = (w, d, h, x, y, z) => H.box(THREE, mats.wood, w, d, h, {r:.002}).geometry.translate(x,y,z);
  add(clamp, plate(.032, .076, .003, 0, 0, .0015), 'clamp_pad', 'yr_black_matte');
  add(clamp, plate(.066, .076, .010, .012, 0, .008), 'clamp', saddle, true);
  add(clamp, plate(.006, .068, .057, -.019, 0, -.024), 'clamp', saddle, true);
  add(clamp, plate(.008, .052, .057, .041, 0, -.024), 'clamp', saddle, true);
  add(clamp, disc(.015,.007).rotateZ(PI/2).translate(.0195,0,-.031), 'clamp_screw','yr_chrome');
  add(clamp, disc(.004,.046).rotateZ(PI/2).translate(.045,0,-.031), 'clamp_screw','yr_chrome');
  add(clamp, disc(.006,.011).rotateZ(PI/2).translate(.064,0,-.031), 'clamp_screw','yr_chrome');
  add(clamp, disc(.002,.055).rotateX(.2).translate(.064,0,-.031), 'clamp_screw','yr_chrome');
  for (let i=0; i<7; i++) {
    add(clamp, ring(.004, .00055).rotateY(PI/2).translate(.024+i*.002,0,-.031),'clamp_screw','yr_chrome');
  }
  const tray = lathe([[0,.013],[.092,.013],[.096,.014],[.098,.017],[.098,.022],[.096,.024],[0,.024]]);
  add(clamp, tray.rotateX(PI/2).translate(.018,0,0), 'fan_tray', saddle);
  const yaw = loft ? .26 : -1.02;
  parts.beds[kind + '_fan_tray'].yaw = yaw;

  // The leads leave the fixed rear of each base. Route in world space to
  // the actual strips under the desk and on the face of the bunk post.
  const world = new THREE.Group();
  const exit = r => [rail + .018*sign + r*sin(yaw), clamp.position.y - r*cos(yaw), room.rail + .037];
  const lead = [exit(.098), exit(.113)];
  if (loft) {
    // Round the entry-facing corner, drop down the outside of the wood,
    // then pass under the raised desk end panel and behind the strip.
    lead.push([-.997,-.526,2.001], [-.998,-.589,1.925], [-1.02,-.618,1.867],
      [-1.063,-.617,1.78], [-1.068,-.616,1.72], [-1.07,-.619,1.3],
      [-1.068,-.616,.87], [-1.074,-.62,.51], [-1.068,-.616,.19],
      [-1.084,-.619,.091], [-1.129,-.61,.033], [-1.19,-.543,.009],
      [-1.263,-.519,.004], [-1.48,-.527,.003], [-1.75,-.511,.003],
      [-1.877,-.46,.003], [-1.985,-.433,.003], [-2.037,-.397,.004],
      [-2.061,-.318,.012], [-2.044,-.272,.069], [-2.011,-.268,.094],
      [-1.985,-.268,.089], [-1.98,-.268,.068]);
    for (const z of [1.72,.87,.19]) {
      add(world, plate(.019,.011,.008,-1.068,-.6155,z), 'fan_cable_clips', 'yr_white');
    }
    add(world, plate(.032,.033,.04,-1.98,-.268,.05), 'fan_plug', 'yr_fan', true);
  } else {
    lead.push([1.006,-.306,1.925], [1.009,-.342,1.822], [1.021,-.368,1.57],
      [1.033,-.383,1.22], [1.046,-.394,.772], [1.056,-.399,.476],
      [1.047,-.406,.322], [1.052,-.409,.208]);
    add(world, plate(.04,.033,.04,1.054,-.409,.19), 'fan_plug', 'yr_fan', true);
  }
  add(world, tube(lead, .0027, loft ? 320 : 154), 'fan_lead', 'yr_fan');

  const caddy = new THREE.Group();
  caddy.position.set(rail, room.y1 - 0.43, room.rail);
  caddy.scale.x = sign;
  organizer(caddy,add,loft);
}

for (const [kind, room] of Object.entries(layout)) {
  accessories(kind, room);
  const loft = kind === 'loft';
  const L = room.y1 - room.y0, W = room.x1 - room.x0 - 0.012; // tackboard
  const deck = room.top - 0.24; // 18 cm mattress + 6 cm filled quilt
  const BED = {
    ...spec.BED, L, W, mattL: L - 2 * room.post - 0.03, mattW: W - 0.10,
    postW: room.post, postD: room.post,
    [kind]: { postH: room.h, guardH: room.rail - deck, deck, deckHi: deck, deckLo: room.low - 0.24 },
  };
  const bed = buildBed({ THREE, mats, H, spec: { ...spec, BED } }, { variant: kind });
  finishSurfaces(THREE, bed, mats);
  // Both headboards face the window. buildBed mirrors the loft internally.
  const sign = loft ? 1 : -1;
  bed.matrixAutoUpdate = false;
  bed.matrix.set(0, 0, sign, loft ? room.x1 - W : room.x0 + W,
                 sign, 0, 0, loft ? room.y0 : room.y1,
                 0, 1, 0, 0,
                 0, 0, 0, 1);
  bed.updateMatrixWorld(true);
  for (const child of bed.children[0].children) {
    if (child.userData.furnishedOnly) {
      bedding(child, loft ? 'loft' : child.position.y === deck ? 'upper' : 'lower');
      continue;
    }
    // Skip the move-in-only mattresses, fake shadows and leaning ladder.
    // Our scan has the end ladders, with a backpack where the ladder goes.
    if (!child.isMesh) continue;
    const { x, y, z } = child.position;
    const end = kind + (x < L / 2 ? '_head' : '_foot');
    const side = z < W / 2 ? '_wall' : '_aisle';
    const level = loft ? kind : y < 1 ? 'bunk_lower' : 'bunk_upper';
    switch (child.material.name) {
      case 'wood': {
        let name;
        if (x === L / 2) name = y > room.top ? kind + '_guard' : level + side + '_rail';
        else if (z === W / 2) name = end + '_rung_' + Math.round(y * BED.rungN / (room.h - 0.08));
        else name = end + side + '_post';
        append(child, name, 'hd_bed_wood', true, undefined, [1 / 1.8, 1 / 1.8]);
        break;
      }
      case 'partition': append(child, level + '_deck', 'yr_white', true); break;
      case 'metalDark': {
        if (z === W / 2) append(child, level + '_brace_' + Math.round(4 * x / L), 'yr_closer', true);
        else append(child, end + '_standards', 'yr_closer');
        break;
      }
      case 'chairBase': append(child, end + (y < 0.02 ? '_feet' : '_inserts'), 'yr_chair_black'); break;
      case 'woodDark': append(child, end + '_pins', 'yr_maple_dark'); break;
      default: throw Error('Unknown bed finish ' + child.material.name);
    }
  }
}

// One local chair mesh set is instanced at each desk. The source faces
// +z with +y up. Our free joint faces +x with +z up.
const chair = buildTaskChair({ THREE, mats, H, spec });
chair.matrixAutoUpdate = false;
chair.matrix.set(0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1);
chair.updateMatrixWorld(true);
chair.traverse(mesh => {
  if (!mesh.isMesh) return;
  const type = mesh.geometry.type;
  if (type === 'BufferGeometry') append(mesh, 'chair_back', 'yr_chair_seat');
  else if (type === 'SphereGeometry') append(mesh, 'chair_cushion', 'yr_chair_seat');
  else if (mesh.material === mats.brushed) append(mesh, 'chair_loops', 'yr_brushed');
  else if (mesh.material === mats.chrome) append(mesh, 'chair_lift', 'yr_chrome');
  else if (mesh.material === mats.chairBlack) append(mesh, 'chair_casters', 'yr_chair_black');
  else if (type === 'TubeGeometry') append(mesh, 'chair_seam', 'yr_chair_black');
  else append(mesh, mesh.parent === chair ? 'chair_base' : 'chair_tilt', 'yr_chair_black');
});

// Round to micrometres for compact, deterministic, portable mesh data.
const json = JSON.stringify(parts, (_, v) => typeof v === 'number' ? Math.round(v * 1e6) / 1e6 : v);
mkdirSync('assets/dorm_hd/beds', { recursive: true });
writeFileSync('assets/dorm_hd/beds/parts.json.gz', gzipSync(json, { level: 9 }));
