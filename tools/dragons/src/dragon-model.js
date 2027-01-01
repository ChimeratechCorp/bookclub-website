// Loads the sculpted dragon and dresses it in its PBR materials.
// The model and textures are made by the scripts in ../model.
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { makeWingMaterial } from './wing-material.js';

const BASE = 'dragon/';
// pose.js drives the membranes with normalised values; these turn them into units.
const BILLOW = 0.3, FLUTTER = 0.03;

function scaled(uniform, k) {
  return { get value() { return uniform.value / k; }, set value(v) { uniform.value = v * k; } };
}

// Fine pores and cracks on top of the baked scales, for close passes.
function addMicroNormal(material, map, repeat, strength) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.microMap = { value: map };
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform sampler2D microMap;')
      .replace('#include <normal_fragment_maps>', THREE.ShaderChunk.normal_fragment_maps.replace(
        'mapN.xy *= normalScale;',
        `mapN.xy += (texture2D(microMap, vNormalMapUv * ${repeat.toFixed(1)}).xy * 2.0 - 1.0) * ${strength.toFixed(2)};\n\tmapN.xy *= normalScale;`,
      ));
  };
}

// Compression squeezes positions into -1..1 and hides the scale in the bone matrices.
// The wing shader moves vertices in real units, so put the membrane back to scale.
function restoreScale(mesh) {
  const { bones, boneInverses } = mesh.skeleton;
  mesh.updateWorldMatrix(true, true);
  const q = new THREE.Matrix4().multiplyMatrices(bones[0].matrixWorld, boneInverses[0]);
  const src = mesh.geometry.attributes.position;
  const pos = new THREE.BufferAttribute(new Float32Array(src.count * 3), 3);
  const v = new THREE.Vector3();
  for (let i = 0; i < src.count; i++) { v.fromBufferAttribute(src, i).applyMatrix4(q); pos.setXYZ(i, v.x, v.y, v.z); }
  mesh.geometry.setAttribute('position', pos);
  mesh.skeleton = new THREE.Skeleton(bones, bones.map((b) => b.matrixWorld.clone().invert()));
}

export async function loadDragon({ renderer, small }) {
  const loader = new THREE.TextureLoader();
  const aniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const tex = async (name, { srgb = false, sized = true, repeat = false } = {}) => {
    const t = await loader.loadAsync(`${BASE}${name}${sized && small ? '-small' : ''}.webp`);
    t.flipY = false;
    t.anisotropy = aniso;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    if (repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping;
    return t;
  };
  const fixed = { sized: false };
  const [gltf, bColor, bNormal, bOrm, kColor, kNormal, kOrm, eColor, micro, mColor, mNormal, mData] = await Promise.all([
    new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(`${BASE}dragon.glb`),
    tex('body_color', { srgb: true }), tex('body_normal'), tex('body_orm'),
    tex('keratin_color', { srgb: true, ...fixed }), tex('keratin_normal', fixed), tex('keratin_orm', fixed),
    tex('eye_color', { srgb: true, ...fixed }), tex('micro_normal', { repeat: true, ...fixed }),
    tex('membrane_color', { srgb: true }), tex('membrane_normal'), tex('membrane_data'),
  ]);

  const flipY = new THREE.Vector2(1, -1); // glTF-style normal maps without tangents
  const pbr = (color, normal, orm, extra) => new THREE.MeshPhysicalMaterial({
    map: color, normalMap: normal, normalScale: flipY, aoMap: orm, roughnessMap: orm, roughness: 1, metalness: 0, ...extra,
  });
  const body = pbr(bColor, bNormal, bOrm, { specularIntensity: 0.9 });
  addMicroNormal(body, micro, 24, 0.45);
  const wing = makeWingMaterial(THREE, { color: mColor, normal: mNormal, data: mData });
  wing.alphaToCoverage = true;
  wing.userData.uniforms.uTranslucency.value = 0.68;
  const materials = {
    body,
    keratin: pbr(kColor, kNormal, kOrm, { clearcoat: 0.25, clearcoatRoughness: 0.35 }),
    mouth: new THREE.MeshPhysicalMaterial({ color: '#35110f', roughness: 0.6, clearcoat: 0.3, clearcoatRoughness: 0.4, side: THREE.DoubleSide }),
    eyes: new THREE.MeshPhysicalMaterial({ map: eColor, roughness: 0.12, clearcoat: 1, clearcoatRoughness: 0.03, emissive: '#ffffff', emissiveMap: eColor, emissiveIntensity: 0.55 }),
    membrane: wing,
  };

  const root = new THREE.Group();
  root.add(gltf.scene);
  const bones = {};
  let membrane;
  gltf.scene.traverse((o) => {
    if (o.isBone) bones[o.name] = o;
    if (!o.isMesh) return;
    const name = o.material.name;
    o.material = materials[name];
    if (name === 'membrane') { o.customDepthMaterial = wing.userData.depthMaterial; membrane = o; }
  });

  root.updateMatrixWorld(true);
  restoreScale(membrane);

  const mouth = new THREE.Object3D();
  mouth.position.set(0.95, -0.14, 0);
  bones.head.add(mouth);

  const u = wing.userData.uniforms;
  return {
    root, bones, mouth, materials,
    wingUniforms: { uBillow: scaled(u.uBillow, BILLOW), uFlutter: scaled(u.uFlutter, FLUTTER), uTime: u.uTime },
  };
}
