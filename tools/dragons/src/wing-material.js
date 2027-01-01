// Skin for the wing membranes: a physically based leather sheet that lets light through
// from behind, and that fills with air and ripples along its free edge.
//
// The geometry needs the custom vertex attributes written by model/wings.py:
//   _billow (float) how far the sheet can belly out here, 0 on the bones
//   _bgrad  (vec3)  bind-space gradient of _billow, keeps the lighting right
//   _edge   (float) 0 at the roots, 1 on the free trailing edge

const VERT_PARS = /* glsl */ `
  attribute float _billow;
  attribute float _edge;
  attribute vec3 _bgrad;
  uniform float uBillow;
  uniform float uFlutter;
  uniform float uTime;
  // Small waves that start inside the wing and travel out to the trailing edge.
  // Returns the height in x and the bind-space (x, z) slope in yz.
  vec3 wingRipple( vec3 p ) {
    float s = p.z < 0.0 ? -1.0 : 1.0;
    float az = abs( p.z );
    float a = uFlutter * _edge * _edge * smoothstep( 0.0, 0.5, _billow );
    float p1 = 5.2 * p.x + 1.7 * az + uTime * 9.0;
    float p2 = 8.3 * p.x - 3.9 * az + uTime * 13.7 + 1.3;
    float p3 = 2.6 * p.x + 5.6 * az + uTime * 6.1 + s;
    float h = 0.55 * sin( p1 ) + 0.25 * sin( p2 ) + 0.35 * sin( p3 );
    float c1 = 0.55 * cos( p1 ), c2 = 0.25 * cos( p2 ), c3 = 0.35 * cos( p3 );
    return a * vec3( h, 5.2 * c1 + 8.3 * c2 + 2.6 * c3, s * ( 1.7 * c1 - 3.9 * c2 + 5.6 * c3 ) );
  }
`;

const NORMAL = /* glsl */ `
  #include <beginnormal_vertex>
  {
    vec3 rp = wingRipple( position );
    vec3 g = _bgrad * uBillow + vec3( rp.y, 0.0, rp.z );
    g -= objectNormal * dot( objectNormal, g );
    objectNormal = normalize( objectNormal - g );
  }
`;

const POSITION = /* glsl */ `
  #include <begin_vertex>
  transformed += normalize( normal ) * ( uBillow * _billow + wingRipple( position ).x );
`;

const FRAG_PARS = /* glsl */ `
  #include <shadowmap_pars_fragment>
  uniform sampler2D dataMap;
  uniform vec3 uThinTint;
  uniform vec3 uThickTint;
  uniform float uTranslucency;
  uniform float uTransmitBias;
`;

// Light that arrives on the far face, is filtered by blood and pigment, and leaves on this
// one. A thin sheet re-emits it almost evenly, with a soft lobe around the light itself.
const TRANSLUCENCY = /* glsl */ `
  #include <lights_fragment_end>
  #if NUM_DIR_LIGHTS > 0
  {
    float thin = texture2D( dataMap, vMapUv ).b;
    vec3 flatN = normalize( mix( nonPerturbedNormal, normal, 0.6 ) );
    // Beer-Lambert: red survives thick skin, green and blue do not.
    vec3 filt = pow( mix( uThickTint, uThinTint, thin ), vec3( 1.0 + 1.6 * ( 1.0 - thin ) ) ) * thin;
    filt *= mix( vec3( 1.0 ), saturate( diffuseColor.rgb * 5.0 ), 0.45 );
    vec3 through = vec3( 0.0 );
    DirectionalLight tl;
    float tShadow;
    #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
      DirectionalLightShadow tls;
    #endif
    #pragma unroll_loop_start
    for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
      tl = directionalLights[ i ];
      tShadow = 1.0;
      #if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_DIR_LIGHT_SHADOWS )
        // The sheet is its own nearest occluder from behind: push the test toward the light.
        tls = directionalLightShadows[ i ];
        tShadow = receiveShadow ? getShadow( directionalShadowMap[ i ], tls.shadowMapSize, tls.shadowIntensity, tls.shadowBias - uTransmitBias, tls.shadowRadius, vDirectionalShadowCoord[ i ] ) : 1.0;
      #endif
      {
        float back = saturate( dot( - flatN, tl.direction ) );
        float lobe = pow( saturate( dot( - geometryViewDir, tl.direction ) ), 6.0 );
        through += tl.color * tShadow * back * ( 0.75 + 0.9 * lobe );
      }
    }
    #pragma unroll_loop_end
    reflectedLight.directDiffuse += through * filt * uTranslucency * RECIPROCAL_PI;
    // A little sky glow comes through as well.
    reflectedLight.indirectDiffuse += getAmbientLightIrradiance( ambientLightColor ) * filt * 0.25 * uTranslucency * RECIPROCAL_PI;
  }
  #endif
`;

/**
 * @param THREE  the three.js namespace
 * @param maps   { color, normal, data } textures (glTF layout: flipY = false). They are configured here.
 * @returns MeshPhysicalMaterial. `material.userData.uniforms` holds uTime, uBillow, uFlutter,
 *          uTranslucency...; `material.userData.depthMaterial` goes on mesh.customDepthMaterial.
 */
export function makeWingMaterial(THREE, { color, normal, data }) {
  for (const t of [color, normal, data]) {
    t.flipY = false;
    t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
    t.anisotropy = Math.max(t.anisotropy || 1, 8);
    t.needsUpdate = true;
  }
  color.colorSpace = THREE.SRGBColorSpace;
  normal.colorSpace = data.colorSpace = THREE.NoColorSpace;

  const uniforms = {
    uTime: { value: 0 },
    uBillow: { value: 0.3 }, // world units along the bind normal; + is up
    uFlutter: { value: 0.012 }, // ripple height at the trailing edge, world units
    uTranslucency: { value: 0.8 },
    uTransmitBias: { value: 0.004 }, // shadow-map depth, raise if backlit skin shows acne
    uThinTint: { value: new THREE.Color().setRGB(0.40, 0.215, 0.150) }, // linear
    uThickTint: { value: new THREE.Color().setRGB(0.17, 0.058, 0.040) },
    dataMap: { value: data },
  };

  const vertex = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\n${VERT_PARS}`)
      .replace('#include <beginnormal_vertex>', NORMAL)
      .replace('#include <begin_vertex>', POSITION);
  };

  const material = new THREE.MeshPhysicalMaterial({
    map: color,
    normalMap: normal,
    normalScale: new THREE.Vector2(1, -1), // glTF green with flipY = false
    roughnessMap: data,
    roughness: 1,
    metalness: 0,
    aoMap: data,
    aoMapIntensity: 1,
    specularIntensity: 0.55,
    side: THREE.DoubleSide,
    shadowSide: THREE.DoubleSide,
    alphaTest: 0.5,
  });
  material.onBeforeCompile = (shader) => {
    vertex(shader);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <shadowmap_pars_fragment>', FRAG_PARS)
      .replace('#include <lights_fragment_end>', TRANSLUCENCY);
  };
  material.customProgramCacheKey = () => 'dragon-wing';

  const depth = new THREE.MeshDepthMaterial({ map: color, alphaTest: 0.5, side: THREE.DoubleSide });
  depth.onBeforeCompile = vertex;
  depth.customProgramCacheKey = () => 'dragon-wing-depth';

  material.userData.uniforms = uniforms;
  material.userData.depthMaterial = depth;
  return material;
}
