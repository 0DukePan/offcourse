import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { QualityTier } from "../types";
import type { PlanPoint, SceneBounds, SceneVec3 } from "./geometry";
import { toScene } from "./geometry";
import { buildEnvironmentLayout, terrainHeight } from "./terrain";

interface EnvironmentProps {
  plan: PlanPoint[];
  seedInput: string;
  quality: QualityTier;
  bounds: SceneBounds;
  droneFocus: SceneVec3 | null;
  simplified?: boolean;
}

function makeFacadeTextures(): { facade: THREE.CanvasTexture; windows: THREE.CanvasTexture } | null {
  if (typeof document === "undefined") return null;
  const facadeCanvas = document.createElement("canvas");
  facadeCanvas.width = 128;
  facadeCanvas.height = 256;
  const fctx = facadeCanvas.getContext("2d");
  const windowCanvas = document.createElement("canvas");
  windowCanvas.width = 128;
  windowCanvas.height = 256;
  const wctx = windowCanvas.getContext("2d");
  if (!fctx || !wctx) return null;
  fctx.fillStyle = "#0d151d";
  fctx.fillRect(0, 0, 128, 256);
  // subtle panel lines
  fctx.fillStyle = "#131e28";
  for (let y = 0; y < 256; y += 32) fctx.fillRect(0, y, 128, 2);
  wctx.fillStyle = "#000000";
  wctx.fillRect(0, 0, 128, 256);
  const cols = 6;
  const rows = 12;
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      const lit = Math.sin(row * 12.9898 + col * 78.233) * 43758.5453;
      const fraction = lit - Math.floor(lit);
      const x = 7 + col * 20;
      const y = 9 + row * 20;
      fctx.fillStyle = fraction > 0.35 ? "#1b2a37" : "#0a1219";
      fctx.fillRect(x, y, 13, 11);
      if (fraction > 0.63) {
        const warm = fraction > 0.86;
        wctx.fillStyle = warm ? "#e8b06e" : "#7cb8cf";
        wctx.fillRect(x + 1, y + 1, 11, 9);
      }
    }
  }
  const facade = new THREE.CanvasTexture(facadeCanvas);
  facade.colorSpace = THREE.SRGBColorSpace;
  facade.wrapS = THREE.RepeatWrapping;
  facade.wrapT = THREE.RepeatWrapping;
  const windows = new THREE.CanvasTexture(windowCanvas);
  windows.colorSpace = THREE.SRGBColorSpace;
  windows.wrapS = THREE.RepeatWrapping;
  windows.wrapT = THREE.RepeatWrapping;
  return { facade, windows };
}

function DuskEnvironmentMap() {
  const gl = useThree((state) => state.gl);
  const scene = useThree((state) => state.scene);
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    const envScene = new THREE.Scene();
    const disposables: Array<{ dispose: () => void }> = [];
    const makePanel = (
      color: number,
      intensity: number,
      position: [number, number, number],
      size: [number, number],
      rotation: [number, number, number],
    ) => {
      const geometry = new THREE.PlaneGeometry(size[0], size[1]);
      const material = new THREE.MeshBasicMaterial({
        color: new THREE.Color(color).multiplyScalar(intensity),
        side: THREE.DoubleSide,
      });
      const panel = new THREE.Mesh(geometry, material);
      panel.position.set(...position);
      panel.rotation.set(...rotation);
      envScene.add(panel);
      disposables.push(geometry, material);
    };
    envScene.background = new THREE.Color("#07111d");
    // Cool overhead fill, warm dusk horizon band, and a bright key direction.
    makePanel(0x17304d, 1.1, [0, 30, 0], [80, 80], [Math.PI / 2, 0, 0]);
    makePanel(0xd6894a, 1.25, [0, 3, -32], [80, 14], [0, 0, 0]);
    makePanel(0x2e5b80, 0.8, [0, 3, 32], [80, 12], [0, Math.PI, 0]);
    makePanel(0xffe4bd, 2.6, [28, 18, -12], [10, 10], [0, Math.PI / 4, 0]);
    makePanel(0x0b1622, 0.6, [-20, -12, 0], [60, 60], [0, Math.PI / 2, 0]);
    const envTarget = pmrem.fromScene(envScene, 0.05);
    const previousEnv = scene.environment;
    const sceneWithIntensity = scene as THREE.Scene & { environmentIntensity?: number };
    const previousIntensity = sceneWithIntensity.environmentIntensity;
    scene.environment = envTarget.texture;
    sceneWithIntensity.environmentIntensity = 0.62;
    return () => {
      scene.environment = previousEnv;
      sceneWithIntensity.environmentIntensity = previousIntensity;
      envTarget.dispose();
      pmrem.dispose();
      for (const item of disposables) item.dispose();
    };
  }, [gl, scene]);
  return null;
}

function SkyDome({ radius }: { radius: number }) {
  const uniforms = useMemo(
    () => ({
      topColor: { value: new THREE.Color("#02060e") },
      horizonColor: { value: new THREE.Color("#17324a") },
      glowColor: { value: new THREE.Color("#d18a54") },
      glowDirection: { value: new THREE.Vector3(0.55, 0.2, -0.8).normalize() },
    }),
    [],
  );
  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        side: THREE.BackSide,
        depthWrite: false,
        uniforms,
        vertexShader: `
          varying vec3 vDirection;
          void main() {
            vDirection = normalize(position);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          }
        `,
        fragmentShader: `
          varying vec3 vDirection;
          uniform vec3 topColor;
          uniform vec3 horizonColor;
          uniform vec3 glowColor;
          uniform vec3 glowDirection;
          void main() {
            vec3 dir = normalize(vDirection);
            float heightMix = smoothstep(-0.05, 0.55, dir.y);
            vec3 base = mix(horizonColor, topColor, heightMix);
            float glow = pow(max(dot(dir, normalize(glowDirection)), 0.0), 8.0);
            float horizonBand = exp(-abs(dir.y) * 9.0) * 0.35;
            vec3 color = base + glowColor * glow * 0.55 + glowColor * horizonBand * 0.35;
            gl_FragColor = vec4(color, 1.0);
          }
        `,
      }),
    [uniforms],
  );
  useEffect(() => () => material.dispose(), [material]);
  return (
    <mesh material={material} renderOrder={-10}>
      <sphereGeometry args={[radius, 40, 24]} />
    </mesh>
  );
}

function Stars({ radius, seed }: { radius: number; seed: number }) {
  const geometry = useMemo(() => {
    const count = 420;
    const positions = new Float32Array(count * 3);
    let state = (seed ^ 0x9e3779b9) >>> 0;
    const rand = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 4294967296;
    };
    for (let i = 0; i < count; i += 1) {
      const theta = rand() * Math.PI * 2;
      const y = 0.06 + rand() * 0.9;
      const r = Math.sqrt(Math.max(0, 1 - y * y));
      positions[i * 3] = Math.cos(theta) * r * radius;
      positions[i * 3 + 1] = y * radius;
      positions[i * 3 + 2] = Math.sin(theta) * r * radius;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    return geo;
  }, [radius, seed]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <points geometry={geometry}>
      <pointsMaterial color="#b9d7f2" size={1.5} sizeAttenuation transparent opacity={0.55} depthWrite={false} />
    </points>
  );
}

function Terrain({
  center,
  half,
  seed,
  segments,
}: {
  center: [number, number];
  half: number;
  seed: number;
  segments: number;
}) {
  const geometry = useMemo(() => {
    const size = half * 2;
    const geo = new THREE.PlaneGeometry(size, size, segments, segments);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const colors = new Float32Array(pos.count * 3);
    const base = new THREE.Color("#101b21");
    const mid = new THREE.Color("#182a2c");
    const high = new THREE.Color("#22343b");
    const temp = new THREE.Color();
    for (let i = 0; i < pos.count; i += 1) {
      const worldX = pos.getX(i) + center[0];
      const worldZ = pos.getZ(i) + center[1];
      const h = terrainHeight(worldX, worldZ, seed);
      pos.setY(i, h);
      const t = Math.max(0, Math.min(1, (h + 0.5) / 4.5));
      if (t < 0.55) temp.copy(base).lerp(mid, t / 0.55);
      else temp.copy(mid).lerp(high, (t - 0.55) / 0.45);
      const noise = Math.sin(worldX * 0.07) * Math.cos(worldZ * 0.06) * 0.025;
      colors[i * 3] = Math.max(0, temp.r + noise);
      colors[i * 3 + 1] = Math.max(0, temp.g + noise);
      colors[i * 3 + 2] = Math.max(0, temp.b + noise);
    }
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    return geo;
  }, [center[0], center[1], half, seed, segments]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <mesh geometry={geometry} position={[center[0], 0, center[1]]} receiveShadow>
      <meshStandardMaterial vertexColors roughness={1} metalness={0} envMapIntensity={0.25} />
    </mesh>
  );
}

function Buildings({
  layout,
  castShadows,
  facade,
  windows,
}: {
  layout: ReturnType<typeof buildEnvironmentLayout>;
  castShadows: boolean;
  facade: THREE.Texture | null;
  windows: THREE.Texture | null;
}) {
  const bodyRef = useRef<THREE.InstancedMesh>(null);
  const roofRef = useRef<THREE.InstancedMesh>(null);
  const count = layout.buildings.length;
  const bodyGeometry = useMemo(() => {
    const geo = new THREE.BoxGeometry(1, 1, 1);
    geo.translate(0, 0.5, 0);
    return geo;
  }, []);
  const roofGeometry = useMemo(() => {
    const geo = new THREE.BoxGeometry(1, 1, 1);
    geo.translate(0, 0.5, 0);
    return geo;
  }, []);
  const material = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: facade ? "#ffffff" : "#1a2632",
        map: facade ?? undefined,
        emissiveMap: windows ?? undefined,
        emissive: new THREE.Color("#ffffff"),
        emissiveIntensity: windows ? 0.62 : 0.0,
        roughness: 0.82,
        metalness: 0.1,
        envMapIntensity: 0.4,
      }),
    [facade, windows],
  );
  const roofMaterial = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        color: "#17212b",
        roughness: 0.85,
        metalness: 0.2,
      }),
    [],
  );
  useLayoutEffect(() => {
    const body = bodyRef.current;
    const roof = roofRef.current;
    if (!body || !roof) return;
    const matrix = new THREE.Matrix4();
    const quat = new THREE.Quaternion();
    const position = new THREE.Vector3();
    const scale = new THREE.Vector3();
    const color = new THREE.Color();
    layout.buildings.forEach((building, index) => {
      const ground = terrainHeight(building.x, building.z, layout.seed);
      quat.setFromAxisAngle(new THREE.Vector3(0, 1, 0), building.rotation);
      position.set(building.x, ground + building.height / 2 - 0.2, building.z);
      scale.set(building.width, building.height + 0.4, building.depth);
      matrix.compose(position, quat, scale);
      body.setMatrixAt(index, matrix);
      body.setColorAt(index, color.setHex(building.color).multiplyScalar(1.15));
      // Roof equipment box.
      position.set(building.x, ground + building.height + 0.1, building.z);
      scale.set(building.width * 0.42, building.roofHeight * 2.2, building.depth * 0.36);
      matrix.compose(position, quat, scale);
      roof.setMatrixAt(index, matrix);
    });
    body.instanceMatrix.needsUpdate = true;
    if (body.instanceColor) body.instanceColor.needsUpdate = true;
    roof.instanceMatrix.needsUpdate = true;
    body.computeBoundingSphere();
    roof.computeBoundingSphere();
  }, [layout]);
  useEffect(() => {
    return () => {
      bodyGeometry.dispose();
      roofGeometry.dispose();
      material.dispose();
      roofMaterial.dispose();
    };
  }, [bodyGeometry, roofGeometry, material, roofMaterial]);
  if (!count) return null;
  return (
    <group>
      <instancedMesh
        ref={bodyRef}
        args={[bodyGeometry, material, count]}
        castShadow={castShadows}
        receiveShadow
        frustumCulled={false}
      />
      <instancedMesh
        ref={roofRef}
        args={[roofGeometry, roofMaterial, count]}
        castShadow={castShadows}
        receiveShadow
        frustumCulled={false}
      />
    </group>
  );
}

function Trees({ layout, seeds, castShadows }: { layout: ReturnType<typeof buildEnvironmentLayout>; seeds: number; castShadows: boolean }) {
  const trunkRef = useRef<THREE.InstancedMesh>(null);
  const crownRef = useRef<THREE.InstancedMesh>(null);
  const count = layout.trees.length;
  const trunkGeo = useMemo(() => {
    const geo = new THREE.CylinderGeometry(0.18, 0.26, 1, 6);
    geo.translate(0, 0.5, 0);
    return geo;
  }, []);
  const crownGeo = useMemo(() => new THREE.IcosahedronGeometry(1, 1), []);
  const trunkMat = useMemo(() => new THREE.MeshStandardMaterial({ color: "#2d2118", roughness: 0.95 }), []);
  const crownMat = useMemo(
    () => new THREE.MeshStandardMaterial({ color: "#ffffff", roughness: 0.9, metalness: 0.0 }),
    [],
  );
  useLayoutEffect(() => {
    const trunk = trunkRef.current;
    const crown = crownRef.current;
    if (!trunk || !crown) return;
    const matrix = new THREE.Matrix4();
    const quat = new THREE.Quaternion();
    const position = new THREE.Vector3();
    const scale = new THREE.Vector3();
    const color = new THREE.Color();
    layout.trees.forEach((tree, index) => {
      const ground = terrainHeight(tree.x, tree.z, layout.seed);
      const trunkHeight = tree.height * 0.42;
      position.set(tree.x, ground, tree.z);
      scale.set(1, trunkHeight, 1);
      matrix.compose(position, quat, scale);
      trunk.setMatrixAt(index, matrix);
      position.set(tree.x, ground + trunkHeight + tree.height * 0.28, tree.z);
      scale.set(tree.radius, tree.height * 0.46, tree.radius);
      matrix.compose(position, quat, scale);
      crown.setMatrixAt(index, matrix);
      crown.setColorAt(index, color.setHex(tree.color));
    });
    trunk.instanceMatrix.needsUpdate = true;
    crown.instanceMatrix.needsUpdate = true;
    if (crown.instanceColor) crown.instanceColor.needsUpdate = true;
    trunk.computeBoundingSphere();
    crown.computeBoundingSphere();
  }, [layout]);
  useEffect(() => {
    return () => {
      trunkGeo.dispose();
      crownGeo.dispose();
      trunkMat.dispose();
      crownMat.dispose();
    };
  }, [trunkGeo, crownGeo, trunkMat, crownMat]);
  if (!count) return null;
  return (
    <group>
      <instancedMesh
        ref={trunkRef}
        args={[trunkGeo, trunkMat, count]}
        castShadow={castShadows}
        receiveShadow
        frustumCulled={false}
      />
      <instancedMesh
        ref={crownRef}
        args={[crownGeo, crownMat, count]}
        castShadow={castShadows}
        receiveShadow
        frustumCulled={false}
      />
    </group>
  );
}

export default function Environment({
  plan,
  seedInput,
  quality,
  bounds,
  droneFocus,
  simplified = false,
}: EnvironmentProps) {
  const layout = useMemo(
    () => buildEnvironmentLayout(plan, seedInput, quality),
    [plan, seedInput, quality],
  );
  const textures = useMemo(() => makeFacadeTextures(), []);
  useEffect(() => {
    return () => {
      textures?.facade.dispose();
      textures?.windows.dispose();
    };
  }, [textures]);
  const lightRef = useRef<THREE.DirectionalLight>(null);
  const targetRef = useRef<THREE.Object3D>(null);
  const shadowSize = quality === "high" ? 2048 : quality === "balanced" ? 1024 : 512;
  const shadowsEnabled = !simplified && quality !== "performance";
  const terrainSegments =
    quality === "high" ? 110 : quality === "balanced" ? 76 : 44;
  const center2d: [number, number] = [bounds.center[0], bounds.center[2]];
  const skyRadius = Math.max(layout.terrainHalf * 5.5, 1600);
  const start = plan[0];
  const startScene = start ? toScene(start.x_m, start.y_m, start.alt_m) : null;
  const startGround = startScene ? terrainHeight(startScene[0], startScene[2], layout.seed) : 0;

  useEffect(() => {
    const light = lightRef.current;
    if (!light) return;
    const camera = light.shadow.camera as THREE.OrthographicCamera;
    const extent = Math.min(Math.max(bounds.span * 0.55, 55), 130);
    camera.left = -extent;
    camera.right = extent;
    camera.top = extent;
    camera.bottom = -extent;
    camera.near = 1;
    camera.far = 420;
    camera.updateProjectionMatrix();
    light.shadow.bias = -0.00035;
    light.shadow.normalBias = 0.04;
  }, [bounds.span, shadowSize]);

  useFrame(() => {
    const light = lightRef.current;
    if (!light) return;
    const focus = droneFocus ?? bounds.center;
    light.position.set(focus[0] + 52, focus[1] + 88, focus[2] + 40);
    const target = targetRef.current ?? light.target;
    target.position.set(focus[0], focus[1] - 10, focus[2]);
    target.updateMatrixWorld();
    if (light.target !== target) light.target = target;
  });

  return (
    <>
      <DuskEnvironmentMap />
      <fog attach="fog" args={["#071019", layout.terrainHalf * 0.55, layout.terrainHalf * 3.9]} />
      <SkyDome radius={skyRadius} />
      {!simplified && quality !== "performance" ? (
        <Stars radius={skyRadius * 0.92} seed={layout.seed} />
      ) : null}
      <hemisphereLight args={["#7da6cc", "#091018", 0.6]} />
      <ambientLight intensity={0.17} color="#9eb9da" />
      <directionalLight
        ref={lightRef}
        castShadow={shadowsEnabled}
        intensity={2.35}
        color="#dceaff"
        position={[bounds.center[0] + 52, bounds.center[1] + 88, bounds.center[2] + 40]}
        shadow-mapSize={[shadowSize, shadowSize]}
        shadow-camera-near={1}
        shadow-camera-far={420}
        shadow-camera-left={-90}
        shadow-camera-right={90}
        shadow-camera-top={90}
        shadow-camera-bottom={-90}
      />
      <object3D ref={targetRef} position={[bounds.center[0], bounds.center[1] - 10, bounds.center[2]]} />
      <directionalLight intensity={0.32} color="#f2b27a" position={[bounds.center[0] - 80, 35, bounds.center[2] - 90]} />
      <Terrain
        center={center2d}
        half={layout.terrainHalf}
        seed={layout.seed}
        segments={simplified ? 36 : terrainSegments}
      />
      {startScene ? (
        <group position={[startScene[0], startGround, startScene[2]]}>
          <mesh position={[0, 0.12, 0]} receiveShadow>
            <cylinderGeometry args={[8.5, 9.2, 0.28, 40]} />
            <meshStandardMaterial color="#1a232c" roughness={0.82} metalness={0.22} />
          </mesh>
          <mesh position={[0, 0.29, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[5.9, 6.15, 48]} />
            <meshStandardMaterial color="#0a1a22" emissive="#22d3ee" emissiveIntensity={0.9} roughness={0.4} />
          </mesh>
          <mesh position={[0, 0.29, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[1.8, 2.0, 28]} />
            <meshStandardMaterial color="#1a252f" emissive="#f59e0b" emissiveIntensity={0.55} roughness={0.5} />
          </mesh>
        </group>
      ) : null}
      <Buildings
        layout={layout}
        castShadows={shadowsEnabled}
        facade={textures?.facade ?? null}
        windows={textures?.windows ?? null}
      />
      <Trees layout={layout} seeds={layout.seed} castShadows={shadowsEnabled} />
      {layout.lights.map((light, index) => {
        const ground = terrainHeight(light.x, light.z, layout.seed);
        return (
          <group key={`pad-light-${index}`} position={[light.x, ground, light.z]}>
            <mesh position={[0, 2.2, 0]} castShadow={shadowsEnabled}>
              <cylinderGeometry args={[0.09, 0.13, 4.4, 8]} />
              <meshStandardMaterial color="#33414f" metalness={0.6} roughness={0.4} />
            </mesh>
            <mesh position={[0, 4.45, 0]}>
              <sphereGeometry args={[0.26, 10, 8]} />
              <meshStandardMaterial color="#16212b" emissive="#f6c177" emissiveIntensity={2.1} />
            </mesh>
          </group>
        );
      })}
    </>
  );
}
