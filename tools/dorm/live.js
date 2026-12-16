// A walkable view of a MuJoCo snapshot. Keep the simulation's right-handed
// Z-up frame everywhere, including the pose of every named camera.
import * as T from '/three.js';
import {Reflector} from '/Reflector.js';
import {contactLight} from '/contact-light.js';

const clamp = T.MathUtils.clamp;
const pose = (obj, {pos, quat: [w, x, y, z]}) => {
  obj.position.fromArray(pos);
  obj.quaternion.set(x, y, z, w);
};

function geometry(part, data, floats, cache) {
  const [a, b, c] = part.size;
  if (part.kind === 'MESH') {
    if (cache.has(part.mesh)) return cache.get(part.mesh);
    const {offset, count} = data.meshes[part.mesh];
    const geo = new T.BufferGeometry();
    const buffer = new T.InterleavedBuffer(new Float32Array(floats, 4 * offset, count * 8), 8);
    geo.setAttribute('position', new T.InterleavedBufferAttribute(buffer, 3, 0));
    geo.setAttribute('normal', new T.InterleavedBufferAttribute(buffer, 3, 3));
    geo.setAttribute('uv', new T.InterleavedBufferAttribute(buffer, 2, 6));
    cache.set(part.mesh, geo);
    return geo;
  }
  if (part.kind === 'CYLINDER') return new T.CylinderGeometry(a, a, 2*b, 32).rotateX(Math.PI/2);
  if (part.kind === 'CAPSULE') return new T.CapsuleGeometry(a, 2*b, 6, 16).rotateX(Math.PI/2);
  if (part.kind === 'SPHERE') return new T.SphereGeometry(a, 32, 16);
  if (part.kind === 'ELLIPSOID') return new T.SphereGeometry(1, 32, 16).scale(a, b, c);
  if (part.kind === 'PLANE') return new T.PlaneGeometry(2*a, 2*b);

  const geo = new T.BoxGeometry(2*a, 2*b, 2*c);
  if (data.materials[part.material].texture) {
    // Meter-space mapping matches the offline renderer, long grain along
    // the larger face dimension, adjacent planks cut from different areas.
    const {position, uv} = geo.attributes;
    for (let i = 0; i < uv.count; i++) {
      const axis = Math.floor(i/8);
      let u = (axis+1) % 3, v = (axis+2) % 3;
      if (part.size[u] < part.size[v]) [u, v] = [v, u];
      uv.setXY(i, position.getComponent(i, u)+part.id*.7263, position.getComponent(i, v)+part.id*1.1375);
    }
  }
  return geo;
}

// Photo UVs on the clothes cover small swatches of the walkthrough. Keep
// those colors, and give the knit its own physical scale on each side of
// the folds. The filtered normal texture averages to neutral at a distance.
function weaveMap() {
  const size = 128, pixels = new Uint8Array(size*size*4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const a = Math.PI*x/2, b = Math.PI*y/2;
      const warp = Math.sin(a)*Math.cos(b/2), weft = Math.sin(b)*Math.cos(a/2);
      pixels.set([128+96*warp,128+96*weft,128+72*(warp+weft),255], 4*(y*size+x));
    }
  }
  const map = new T.DataTexture(pixels, size, size);
  map.wrapS = map.wrapT = T.RepeatWrapping;
  map.magFilter = T.LinearFilter;
  map.minFilter = T.LinearMipmapLinearFilter;
  map.generateMipmaps = map.needsUpdate = true;
  return map;
}

function fabricFinish(mat, yarn) {
  const finish = {hd_cloth_cotton:[.84,.14],hd_cloth_fleece:[.93,.26],
    hd_cloth_puffer_shell:[.34,.045],hd_cloth_twill:[.69,.08]};
  [mat.roughness, mat.sheen] = finish[mat.name] || [.85,.14];
  mat.sheenColor.set(0xe4e1dc);
  mat.sheenRoughness = .78;
  mat.onBeforeCompile = shader => {
    shader.uniforms.yarn = {value:yarn};
    shader.vertexShader = 'varying vec3 fiberPosition;\n' + shader.vertexShader.replace(
      '#include <begin_vertex>', '#include <begin_vertex>\nfiberPosition = (modelMatrix * vec4(position,1.)).xyz;');
    shader.fragmentShader = 'varying vec3 fiberPosition; uniform sampler2D yarn;\n' +
      shader.fragmentShader.replace('#include <normal_fragment_maps>', `
        #include <normal_fragment_maps>
        vec3 woven = fiberPosition * 29.;
        vec3 n = inverseTransformDirection(normal, viewMatrix);
        vec3 tx = texture2D(yarn, woven.yz).rgb - .5;
        vec3 ty = texture2D(yarn, woven.zx).rgb - .5;
        vec3 tz = texture2D(yarn, woven.xy).rgb - .5;
        vec3 w = n*n;
        vec3 fiber = w.x*vec3(0.,tx.xy) + w.y*vec3(ty.y,0.,ty.x) + w.z*vec3(tz.xy,0.);
        normal = normalize(normal + .22*mat3(viewMatrix)*fiber);
        diffuseColor.rgb *= 1. + .16*dot(w,vec3(tx.z,ty.z,tz.z));
      `);
  };
}

// The screen-space pass can't see the underside of the tread. Approximate the
// occlusion on the carpet in ankle coordinates and fade it out as a foot lifts.
function slideContact(floor, feet) {
  const shown = {value:false};
  if (!floor || feet.length !== 2) return shown;
  const transforms = feet.map(foot => {
    foot.updateMatrixWorld();
    return foot.matrixWorld.clone().invert();
  });
  const finish = floor.onBeforeCompile;
  floor.onBeforeCompile = shader => {
    finish(shader);
    shader.uniforms.toAnkle = {value:transforms};
    shader.uniforms.slidesShown = shown;
    shader.fragmentShader = 'uniform mat4 toAnkle[2]; uniform bool slidesShown;\n' +
      shader.fragmentShader.replace('#include <color_fragment>', `
        #include <color_fragment>
        if (slidesShown) {
          for (int i=0; i<2; i++) {
            vec3 p = (toAnkle[i] * vec4(fiberPosition, 1.)).xyz;
            float radius = mix(.046, .053, smoothstep(-.03, .09, p.x));
            p.x -= clamp(p.x, -.035, .110);
            float edge = length(p.xy) - radius;
            float gap = abs(p.z + .035);
            float cover = .57 * (1. - smoothstep(-.012, .012, edge)) +
                          .36 * (1. - smoothstep(-.015, .056, edge));
            diffuseColor.rgb *= 1. - cover * (1. - smoothstep(.002, .040, gap));
          }
        }
      `);
  };
  return shown;
}

async function materials(data, renderer, yarn) {
  const loader = new T.TextureLoader();
  const maps = new Map();
  const result = {};
  await Promise.all(Object.entries(data.materials).map(async ([name, surface]) => {
    const color = new T.Color().setRGB(...surface.color.slice(0,3), T.SRGBColorSpace);
    const fabric = /cloth|bedding|curtain|blanket|sheet|pillow|denim|seat|shirt|towel|floor|jersey/.test(name);
    const metal = /hd_ganesha_brass|hd_study_metal|brushed|chrome|brass|alu|closer|mirror|^metal$/.test(name);
    const shiny = /hd_glass_display|hd_device_control|mw_glass|hd_smoked|hd_purifier_controls|^yr_black$|screen_off|mirror|laptop|microwave|fridge/.test(name);
    const molded = /plastic|bottle|fan|woozoo|purifier|hd_abs|hd_pack_/.test(name);
    const Material = fabric ? T.MeshPhysicalMaterial : T.MeshStandardMaterial;
    const mat = new Material({
      name, color, metalness: metal ? .64 : .015,
      roughness: shiny ? .19 : metal ? .32 : molded ? .34 : .54,
      side: T.DoubleSide,
    });
    if (fabric) fabricFinish(mat, yarn);
    if (name === 'yash_slide_foam') mat.roughness = .78;
    if (surface.texture) {
      const key = surface.texture+'@'+surface.repeat;
      if (!maps.has(key)) maps.set(key, loader.loadAsync('/frame/'+surface.texture));
      const map = mat.map = await maps.get(key);
      map.colorSpace = T.SRGBColorSpace;
      map.anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 8);
      map.wrapS = map.wrapT = T.RepeatWrapping;
      map.repeat.fromArray(surface.repeat);
      if (/wall|ceiling|white|wood|floor|tackboard|curtain/.test(name)) {
        mat.bumpMap = map;
        mat.bumpScale = name === 'hd_floor' ? .34 : .115;
      }
    }
    if (surface.color[3] < 1) {
      mat.transparent = true;
      mat.depthWrite = false;
      mat.side = T.FrontSide;
      mat.opacity = name === 'hd_glazing' ? .055 : .31;
      mat.roughness = .14;
    }
    if (name === 'hd_view' || name === 'yr_screen_on' || name === 'yr_desk_laptop') {
      mat.emissiveMap = mat.map;
      mat.emissive.set(0xffffff);
      mat.emissiveIntensity = name === 'hd_view' ? 3.6 : .86;
      mat.color.set(0x000000);
    }
    if (name === 'hd_device_led') mat.emissive.set(0xff3322).multiplyScalar(1.9);
    if (name === 'hd_hall_light') mat.emissive.set(0xffdfba).multiplyScalar(3);
    if (name === 'yr_mirror') {
      mat.metalness = .96;
      mat.roughness = .06;
    }
    result[name] = mat;
  }));
  return result;
}

// Capture the furnished room once for rough, view-dependent reflections,
// especially on the dark monitors and stainless hardware.
function reflections(renderer, scene, mats) {
  if (!renderer.extensions.has('EXT_color_buffer_float')) return;
  const target = new T.WebGLCubeRenderTarget(128, {type:T.HalfFloatType});
  const probe = new T.CubeCamera(.04, 18, target);
  probe.position.set(-.3, .12, 1.27);
  renderer.shadowMap.needsUpdate = true;
  probe.update(renderer, scene);
  const generator = new T.PMREMGenerator(renderer);
  const radiance = generator.fromCubemap(target.texture);
  generator.dispose();
  target.dispose();
  for (const mat of Object.values(mats)) {
    if (mat.roughness > .35) continue;
    mat.envMap = radiance.texture;
    mat.needsUpdate = true;
  }
  return radiance;
}

function lighting(scene, mats) {
  const sky = new T.HemisphereLight(0xe2efff, 0xf2d1b2, 1.1);
  sky.position.set(0, .42, 1);
  const sun = new T.DirectionalLight(0xffe2b0, 3.25);
  sun.position.set(-2.1, 4.6, 3.1);
  sun.target.position.set(.1, .1, 1);
  Object.assign(sun.shadow.camera, {left:-3, right:3, top:3, bottom:-3, near:.1, far:10});
  sun.shadow.camera.updateProjectionMatrix();
  const ceiling = new T.SpotLight(0xffddae, 10, 6, 1.43, .72, 1.55);
  ceiling.position.set(0, -.15, 2.78);
  ceiling.target.position.set(0, -.15, 0);
  ceiling.shadow.camera.near = .06;
  for (const light of [ceiling, sun]) {
    light.castShadow = true;
    light.shadow.mapSize.set(2048, 2048);
    light.shadow.bias = -.00018;
    light.shadow.normalBias = .004;
    light.shadow.radius = 3;
    scene.add(light, light.target);
  }
  const window = new T.PointLight(0xcce4ff, 3.5, 4.8, 1.6);
  window.position.set(0, 1.98, 1.93);
  const hall = new T.PointLight(0xffcc93, 3.3, 2.65);
  hall.position.set(.08, -2.87, 2.24);
  const bounce = new T.PointLight(0xffedd3, 2.8, 5, 1.3);
  bounce.position.set(.1, -.39, 1.5);
  const closet = new T.PointLight(0xffeedc, 1, 2.55, 1.5);
  closet.position.set(.86, -.66, 1.63);
  const monitorBar = new T.PointLight(0xffe6c0, .46, 1.2, 1.35);
  monitorBar.position.set(-1.64,.042,1.295);
  scene.add(sky, window, hall, bounce, closet, monitorBar);
  return on => {
    sky.intensity = on ? 1.35 : .44;
    ceiling.intensity = on ? 9.8 : 0;
    bounce.intensity = on ? 1.85 : 0;
    closet.intensity = on ? 1.25 : 0;
    monitorBar.intensity = on ? .46 : 0;
    for (const mat of Object.values(mats)) {
      if (mat.roughness > .35) continue;
      const intensity = mat.name === 'yr_mirror' ? .94 : mat.roughness < .24 ? .66 : .19;
      mat.envMapIntensity = intensity*(on ? 1 : .45);
    }
    if (mats.hd_desk_strip) mats.hd_desk_strip.emissive.set(0xffedd5).multiplyScalar(on ? 2.3 : 0);
    for (const name of ['lightbox_lens', 'yr_lamp_globe']) {
      mats[name].emissive.set(0xffdfaa).multiplyScalar(on ? 4.5 : 0);
    }
  };
}

function contactPass(renderer, eye, scene) {
  // EECS Time's AO pass accounts for unseen overhangs above the desk and
  // beneath the beds. Build its Y-up frames from the five actual slabs.
  scene.updateMatrixWorld(true);
  const slabs = ['loft_deck', 'bunk_upper_deck', 'bunk_lower_deck', 'loft_desk_top', 'window_desk_top'];
  const surfaces = slabs.map(name => {
    const slab = scene.getObjectByName(name);
    const bounds = new T.Box3().setFromObject(slab, true);
    const size = bounds.getSize(new T.Vector3());
    const matrixWorld = new T.Matrix4().makeRotationX(Math.PI/2);
    matrixWorld.setPosition(bounds.getCenter(new T.Vector3()));
    return {object:{matrixWorld}, center:[0,0,0], w:size.x, d:size.y,
      opacity:name.endsWith('deck') ? .38 : .48};
  });
  return contactLight(renderer, eye, surfaces);
}

export async function start(canvas) {
  const [data, floats] = await Promise.all([
    fetch('/frame/scene.json').then(r => r.json()),
    fetch('/frame/geometry.bin').then(r => r.arrayBuffer()),
  ]);
  const renderer = new T.WebGLRenderer({canvas, antialias:true, powerPreference:'high-performance'});
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  const scene = new T.Scene();
  scene.background = new T.Color(0x1b2026);
  const yarn = weaveMap();
  const mats = await materials(data, renderer, yarn);
  const cache = new Map(), roof = [], bots = [], mirrors = [];
  const bodies = data.bodies.map(b => {
    const group = new T.Group();
    group.name = b.name;
    pose(group, b);
    scene.add(group); // body poses already in world space
    return group;
  });
  for (const [i, body] of bodies.entries()) {
    let root = i;
    while (data.bodies[root].parent) root = data.bodies[root].parent;
    if (data.bodies[root].name === 'pelvis') {
      bots.push(body);
      body.visible = false;
    }
  }
  for (const part of data.parts) {
    const mesh = new T.Mesh(geometry(part, data, floats, cache), mats[part.material]);
    mesh.name = part.name;
    pose(mesh, part);
    mesh.castShadow = !mesh.material.transparent && part.material !== 'hd_view';
    mesh.receiveShadow = part.material !== 'hd_view';
    mesh.userData.body = part.body;
    bodies[part.body].add(mesh);
    if (part.material === 'yr_mirror' && renderer.extensions.has('EXT_color_buffer_float')) {
      // The reflective plane only appears in a first-person view. Each reflected
      // camera sees the metal-backed glass and never invokes the other mirror.
      const [depth, width, height] = part.size;
      const direction = bodies[part.body].position.x < 0 ? 1 : -1;
      const plane = new Reflector(new T.PlaneGeometry(height*2, width*2),
        {color:0xb6bbbd, textureWidth:960, textureHeight:960, multisample:0, clipBias:.0001});
      plane.rotation.y = direction*Math.PI/2;
      plane.position.copy(mesh.position);
      plane.position.x += direction*(depth+.00018);
      plane.layers.set(1);
      plane.name = mesh.name;
      plane.userData.body = part.body;
      bodies[part.body].add(plane);
      mirrors.push(plane);
    }
    if (part.group === 1) roof.push(mesh);
  }
  const feet = data.parts.filter(p => p.material === 'yash_slide_foam').map(p => bodies[p.body]);
  const slidesShown = slideContact(mats.hd_floor, feet);
  const setLights = lighting(scene, mats);
  const leaf = bodies.find(b => b.name === 'door');
  const paddle = bodies.find(b => b.name === 'light_switch_body');
  let open = true, on = data.lights_on;
  setLights(on);
  const radiance = reflections(renderer, scene, mats);

  const eye = new T.PerspectiveCamera(60, 1, .013, 35);
  eye.layers.enable(1);
  const plan = new T.OrthographicCamera(-3, 3, 3, -3, .01, 25);
  const contact = contactPass(renderer, eye, scene);
  let camera, pitch, yaw, dirty = true;
  function updateLens() {
    // Keep both feet in frame in a narrow preview pane.
    eye.zoom = eye.name === 'cam_slides' ? Math.min(1, eye.aspect / 1.48) : 1;
    eye.updateProjectionMatrix();
  }
  function resize() {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1;
    const ratio = Math.min(window.devicePixelRatio || 1, 1.75, Math.sqrt(2600000/(w*h)));
    renderer.setDrawingBufferSize(w, h, ratio);
    eye.aspect = w/h;
    updateLens();
    const half = data.cameras.cam_plan.fovy*.52/Math.min(1, eye.aspect);
    plan.top = half; plan.right = half*eye.aspect;
    plan.bottom = -half; plan.left = -plan.right;
    plan.updateProjectionMatrix();
    dirty = true;
  }
  function select(name) {
    const view = data.cameras[name];
    camera = view.ortho ? plan : eye;
    camera.position.fromArray(view.pos);
    camera.quaternion.setFromRotationMatrix(new T.Matrix4().set(
      ...view.rot[0], 0, ...view.rot[1], 0, ...view.rot[2], 0, 0, 0, 0, 1));
    if (view.ortho) {
      plan.zoom = 1;
      plan.updateProjectionMatrix();
    } else {
      eye.name = name;
      eye.fov = view.fovy;
      updateLens();
      const dir = eye.getWorldDirection(new T.Vector3());
      yaw = Math.atan2(-dir.x, dir.y);
      pitch = Math.asin(dir.z);
    }
    for (const obj of roof) obj.visible = !view.ortho;
    renderer.shadowMap.needsUpdate = dirty = true;
  }
  function announce(detail) {
    canvas.dispatchEvent(new CustomEvent('dormchange', {detail}));
    renderer.shadowMap.needsUpdate = dirty = true;
  }
  function door(value) {
    open = value;
    announce({door:open});
  }
  function lights(value) {
    on = value;
    setLights(on);
    paddle.rotation.y = on ? -.25 : .25;
    announce({lights:on});
  }
  function robot(value) {
    for (const body of bots) body.visible = value;
    slidesShown.value = value;
    announce({robot:value});
  }

  const keys = new Set(), controller = new AbortController();
  const listen = (target, type, action) => target.addEventListener(type, action, {signal:controller.signal});
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  canvas.style.touchAction = 'none';
  const pointer = new T.Vector2(), ray = new T.Raycaster();
  function click(event) {
    const rect = canvas.getBoundingClientRect();
    pointer.set(2*(event.clientX-rect.left)/rect.width-1, 1-2*(event.clientY-rect.top)/rect.height);
    ray.setFromCamera(pointer, camera);
    const hit = ray.intersectObjects(bodies.filter(b => b.visible), true)
      .find(({object}) => object.visible && !object.material.transparent);
    if (!hit) return;
    const name = hit.object.parent.name;
    const part = hit.object.name;
    const body = data.bodies[hit.object.userData.body];
    const joint = body.joints?.map(j => j.name).join(', ');
    const label = [name, part !== name && part, joint].filter(Boolean).join('  /  ');
    canvas.dispatchEvent(new CustomEvent('dormchange', {detail:{object:label}}));
    if (name === 'door') door(!open);
    if (name === 'light_switch_body' || name === 'shelf_outlet') lights(!on);
  }
  let drag;
  listen(canvas, 'pointerdown', e => {
    if (e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    drag = {id:e.pointerId, x:e.clientX, y:e.clientY, distance:0};
  });
  listen(canvas, 'pointermove', e => {
    if (drag?.id !== e.pointerId) return;
    const dx = e.clientX-drag.x, dy = e.clientY-drag.y;
    drag.distance += Math.hypot(dx, dy);
    drag.x = e.clientX; drag.y = e.clientY;
    if (camera === plan) {
      plan.position.x -= (plan.right-plan.left)*dx/canvas.clientWidth/plan.zoom;
      plan.position.y += (plan.top-plan.bottom)*dy/canvas.clientHeight/plan.zoom;
    } else {
      const scale = T.MathUtils.degToRad(eye.fov)/canvas.clientHeight;
      yaw -= dx*scale;
      pitch = clamp(pitch-dy*scale, -1.54, 1.54);
      eye.rotation.set(Math.PI/2+pitch, 0, yaw, 'ZXY');
    }
    dirty = true;
  });
  listen(canvas, 'pointerup', e => {
    if (drag?.id === e.pointerId && drag.distance < 5) click(e);
    drag = null;
  });
  listen(canvas, 'pointercancel', () => { drag = null; });
  listen(window, 'keydown', e => {
    if (!e.metaKey && !e.ctrlKey && !e.altKey) keys.add(e.code);
  });
  listen(window, 'keyup', e => keys.delete(e.code));
  listen(window, 'blur', () => keys.clear());

  function move(forward, right, up) {
    const p = camera.position, a = camera === plan ? 0 : yaw;
    p.x += right*Math.cos(a)-forward*Math.sin(a);
    p.y += right*Math.sin(a)+forward*Math.cos(a);
    if (camera === eye) {
      p.x = clamp(p.x,-2.02,2.02);
      p.y = clamp(p.y,-3.69,1.97);
      p.z = clamp(p.z+up,.10,2.35);
    }
    dirty = true;
  }
  listen(canvas, 'wheel', e => {
    e.preventDefault();
    if (camera === plan) {
      plan.zoom = clamp(plan.zoom*Math.exp(-e.deltaY*.002), .75, 5);
      plan.updateProjectionMatrix();
      dirty = true;
    } else move(clamp(-e.deltaY*.0018, -.35, .35), 0, 0);
  });
  const axis = (a,b) => Number(keys.has('Key'+a))-Number(keys.has('Key'+b));
  let frame, last = performance.now();
  function tick(time) {
    const dt = Math.min((time-last)*.001, .065);
    last = time;
    const speed = dt * (keys.has('ShiftLeft') ? 2.1 : 1.1);
    if (keys.size) move(axis('W','S')*speed, axis('D','A')*speed, axis('E','Q')*speed);
    const target = open ? -Math.PI/2 : 0;
    if (leaf.rotation.z !== target) {
      leaf.rotation.z = T.MathUtils.damp(leaf.rotation.z, target, 10, dt);
      if (Math.abs(leaf.rotation.z-target) < .001) leaf.rotation.z = target;
      renderer.shadowMap.needsUpdate = dirty = true;
    }
    if (dirty) {
      if (camera === eye) contact.render(scene);
      else renderer.render(scene, plan);
    }
    dirty = false;
    frame = requestAnimationFrame(tick);
  }
  resize();
  select('cam_interior');
  tick(last);
  return {camera:select, door, lights, robot, dispose() {
    cancelAnimationFrame(frame);
    controller.abort();
    observer.disconnect();
    contact.dispose();
    radiance?.dispose();
    for (const mirror of mirrors) mirror.dispose();
    yarn.dispose();
    scene.traverse(o => { o.geometry?.dispose(); o.shadow?.dispose(); });
    for (const m of Object.values(mats)) { m.map?.dispose(); m.dispose(); }
    renderer.dispose();
  }};
}
