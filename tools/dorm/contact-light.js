// Depth-based ambient occlusion for the furnished room and for the items the
// user adds. Reuse the depth from the beauty pass so curved textiles, rails
// and fine details do not require another render of the room.
import * as THREE from '/three.js';
import { FullScreenQuad } from '/Pass.js';

const vertexShader = /* glsl */`
  varying vec2 coord;
  void main() {
    coord = uv;
    gl_Position = vec4(position.xy,0.,1.);
  }
`;
const depth = /* glsl */`
  varying vec2 coord;
  uniform vec2 pixel;
  uniform vec2 slope;
  uniform vec2 clip;
  uniform sampler2D zBuffer;
  float depthAt(vec2 uv) {
    return clip.x / (1. - texture2D(zBuffer, uv).r * clip.y);
  }
  vec3 viewPoint(vec2 uv) {
    return vec3((uv * 2. - 1.) * slope, -1.) * depthAt(uv);
  }
`;
const obscurance = /* glsl */`
  ${depth}
  // A screen sample cannot see a bed platform directly above it. Include
  // the five large horizontal surfaces even when they are out of frame.
  uniform mat4 toDeck[5];
  uniform vec3 extent[5];
  float overhang(vec3 pos, vec3 size) {
    float below = -pos.y;
    float width = .05 + .38*max(0.,below);
    vec2 distanceToEdge = size.xy - abs(pos.xz);
    vec2 cover = smoothstep(vec2(-width),vec2(width),distanceToEdge);
    return 1. - size.z * cover.x*cover.y * smoothstep(.022,.10,below)
      * (1. - smoothstep(.45,1.95,below));
  }
  // Select the local tangent on this side of a silhouette.
  vec3 tangentAt(vec3 p, vec2 delta) {
    vec3 a = p - viewPoint(coord - delta);
    vec3 b = viewPoint(coord + delta) - p;
    return abs(a.z) < abs(b.z) ? a : b;
  }
  void main() {
    vec3 p = viewPoint(coord);
    vec3 dx = tangentAt(p,vec2(pixel.x,0.));
    vec3 dy = tangentAt(p,vec2(0.,pixel.y));
    vec3 n = normalize(cross(dx,dy));
    float phi = 6.283 * fract(52.982 * fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    vec2 turn = vec2(cos(phi),sin(phi));
    float shade = 0.;
    // Quadratic spacing concentrates samples at joints while the outer
    // samples gather the broad shadow under the desk and along the walls.
    vec2 radius = .63 / (-2. * p.z * slope);
    const int count = 28;
    for (int i = 0; i < count; i++) {
      float t = (float(i)+.5)/float(count);
      vec2 uv = coord + turn * (radius * t*t + 1.5 * pixel);
      vec3 v = viewPoint(uv) - p;
      float d = max(.0001,length(v));
      float occ = max(0.,dot(n,v)/d - .045);
      shade += occ * (1.-smoothstep(.12,.72,d));
      turn = mat2(-.73737,.67549,-.67549,-.73737) * turn;
    }
    float visible = exp(-5.5 * shade / float(count));
    for (int i=0;i<5;i++) {
      visible *= overhang((toDeck[i]*vec4(p,1.)).xyz,extent[i]);
    }
    gl_FragColor = vec4(visible,0.,0.,1.);
  }
`;
// A small low-resolution light spill around overexposed highlights. Clamp
// before filtering so a single hot pixel cannot light up the whole pass.
const highlights = /* glsl */`
  varying vec2 coord;
  uniform sampler2D beauty;
  uniform vec2 slope;
  void main() {
    vec3 glow = vec3(0.);
    for (int j=-2; j<=2; j++) {
      for (int i=-2; i<=2; i++) {
        vec2 uv = coord + vec2(float(i),float(j)) * .006 / slope;
        glow += clamp(texture2D(beauty,uv).rgb - .73, 0., 2.0);
      }
    }
    gl_FragColor = vec4(glow / 50.,1.);
  }
`;

const composite = /* glsl */`
  ${depth}
  uniform sampler2D beauty;
  uniform sampler2D occlusion;
  uniform sampler2D bloom;
  void main() {
    float z = depthAt(coord);
    float total = 0., sum = 0.;
    // Bilateral reconstruction avoids dark outlines against the glass.
    for (int j=-1;j<=1;j++) {
      for (int i=-1;i<=1;i++) {
        vec2 offset = vec2(float(i),float(j));
        vec2 uv = coord + offset * pixel * 1.63;
        float w = 1./(1.+dot(offset,offset)*.35 + abs(depthAt(uv)-z)*135.);
        total += w;
        sum += texture2D(occlusion,uv).r*w;
      }
    }
    float visibility = clamp(sum/total,.19,1.);
    vec3 color = texture2D(beauty,coord).rgb;
    color *= mix(vec3(visibility),vec3(1.),smoothstep(.85,2.5,color.g));
    color += texture2D(bloom,coord).rgb * .12;
    vec2 lens = coord-.5;
    color *= 1.035 - .51*dot(lens,lens);
    gl_FragColor = vec4(color,1.);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export function contactLight(renderer, camera, surfaces) {
  if (!renderer.extensions.has('EXT_color_buffer_float') || surfaces.some(s => !s.object)) {
    return { render: scene => renderer.render(scene, camera), dispose() {} };
  }
  const size = new THREE.Vector2();
  const sceneTarget = new THREE.WebGLRenderTarget(1, 1, {
    type: THREE.HalfFloatType, samples: 4,
    depthTexture: new THREE.DepthTexture(1, 1, THREE.UnsignedIntType),
  });
  const glow = new THREE.WebGLRenderTarget(1, 1, { depthBuffer: false });
  const shadows = new THREE.WebGLRenderTarget(1, 1, { format: THREE.RedFormat, depthBuffer: false });
  const toDeck = surfaces.map(() => new THREE.Matrix4());
  const offsets = surfaces.map(({ center }) => new THREE.Matrix4().makeTranslation(...center.map(v => -v)));
  const uniforms = {
    toDeck: { value: toDeck },
    extent: { value: surfaces.map(s => new THREE.Vector3(s.w / 2, s.d / 2, s.opacity)) },
    zBuffer: { value: sceneTarget.depthTexture },
    beauty: { value: sceneTarget.texture },
    occlusion: { value: shadows.texture },
    bloom: { value: glow.texture },
    slope: { value: new THREE.Vector2() },
    pixel: { value: new THREE.Vector2() },
    clip: { value: new THREE.Vector2(camera.near, 1 - camera.near / camera.far) },
  };
  const pass = fragmentShader => new FullScreenQuad(new THREE.ShaderMaterial({
    vertexShader, fragmentShader, uniforms, depthTest: false, depthWrite: false,
  }));
  const ao = pass(obscurance), light = pass(highlights), output = pass(composite);

  return {
    render(scene) {
      renderer.getDrawingBufferSize(size);
      sceneTarget.setSize(size.x, size.y);
      shadows.setSize(Math.ceil(size.x * 0.66), Math.ceil(size.y * 0.66));
      glow.setSize(Math.ceil(size.x / 12), Math.ceil(size.y / 12));
      uniforms.pixel.value.set(1 / size.x, 1 / size.y);
      const p = camera.projectionMatrix.elements;
      uniforms.slope.value.set(1 / p[0], 1 / p[5]);
      renderer.setRenderTarget(sceneTarget);
      renderer.render(scene, camera);
      for (const [i, surface] of surfaces.entries()) {
        toDeck[i].copy(surface.object.matrixWorld).invert().multiply(camera.matrixWorld).premultiply(offsets[i]);
      }
      renderer.setRenderTarget(shadows);
      ao.render(renderer);
      renderer.setRenderTarget(glow);
      light.render(renderer);
      renderer.setRenderTarget(null);
      output.render(renderer);
    },
    dispose() {
      sceneTarget.dispose();
      glow.dispose();
      light.material.dispose();
      shadows.dispose();
      ao.material.dispose();
      output.material.dispose();
      output.dispose();
    },
  };
}
