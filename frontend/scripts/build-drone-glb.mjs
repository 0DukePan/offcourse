#!/usr/bin/env node
// Generate the project-owned, MIT-licensed detailed quadcopter GLB digital twin.
// No third-party meshes or textures are used; every component is authored below.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import * as THREE from "three";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";

if (typeof globalThis.FileReader === "undefined") {
  globalThis.FileReader = class FileReader {
    constructor() {
      this.result = null;
      this.onloadend = null;
      this.onload = null;
      this.onerror = null;
    }
    readAsArrayBuffer(blob) {
      blob.arrayBuffer().then((buffer) => {
        this.result = buffer;
        if (typeof this.onloadend === "function") this.onloadend();
        if (typeof this.onload === "function") this.onload();
      }).catch((error) => {
        if (typeof this.onerror === "function") this.onerror(error);
      });
    }
    readAsDataURL(blob) {
      blob.arrayBuffer().then((buffer) => {
        const base64 = Buffer.from(buffer).toString("base64");
        this.result = `data:${blob.type || "application/octet-stream"};base64,${base64}`;
        if (typeof this.onloadend === "function") this.onloadend();
        if (typeof this.onload === "function") this.onload();
      }).catch((error) => {
        if (typeof this.onerror === "function") this.onerror(error);
      });
    }
  };
}

const here = dirname(fileURLToPath(import.meta.url));
const outDir = resolve(here, "..", "public", "models");
const outGlb = resolve(outDir, "quadcopter.glb");
const outLicense = resolve(outDir, "quadcopter.license.json");
mkdirSync(outDir, { recursive: true });

const materials = {
  carbon: new THREE.MeshStandardMaterial({
    name: "CarbonFiber_Dark",
    color: 0x2c3948,
    metalness: 0.35,
    roughness: 0.42,
  }),
  carbonLight: new THREE.MeshStandardMaterial({
    name: "CarbonFiber_Weave",
    color: 0x3b4a5b,
    metalness: 0.28,
    roughness: 0.5,
  }),
  aluminum: new THREE.MeshStandardMaterial({
    name: "AnodizedAluminum",
    color: 0xcdd7e4,
    metalness: 0.88,
    roughness: 0.26,
  }),
  darkMetal: new THREE.MeshStandardMaterial({
    name: "Gunmetal",
    color: 0x4b5a6d,
    metalness: 0.72,
    roughness: 0.34,
  }),
  rubber: new THREE.MeshStandardMaterial({
    name: "RubberGrip",
    color: 0x0c1016,
    metalness: 0.05,
    roughness: 0.88,
  }),
  prop: new THREE.MeshStandardMaterial({
    name: "PropellerComposite",
    color: 0x304154,
    metalness: 0.2,
    roughness: 0.38,
  }),
  lens: new THREE.MeshStandardMaterial({
    name: "CameraLensGlass",
    color: 0x0a101a,
    metalness: 0.55,
    roughness: 0.06,
  }),
  battery: new THREE.MeshStandardMaterial({
    name: "BatteryPack",
    color: 0x2a4059,
    metalness: 0.25,
    roughness: 0.55,
  }),
  copper: new THREE.MeshStandardMaterial({
    name: "MotorCopper",
    color: 0xc47a45,
    metalness: 0.85,
    roughness: 0.3,
  }),
  ledRed: new THREE.MeshStandardMaterial({
    name: "LED_Red",
    color: 0x260406,
    emissive: 0xff3045,
    emissiveIntensity: 2.6,
    metalness: 0.1,
    roughness: 0.3,
  }),
  ledGreen: new THREE.MeshStandardMaterial({
    name: "LED_Green",
    color: 0x042016,
    emissive: 0x36f59a,
    emissiveIntensity: 2.4,
    metalness: 0.1,
    roughness: 0.3,
  }),
  ledWhite: new THREE.MeshStandardMaterial({
    name: "LED_Strobe",
    color: 0x1b2430,
    emissive: 0xd8edff,
    emissiveIntensity: 1.8,
    metalness: 0.1,
    roughness: 0.3,
  }),
};

function mesh(geometry, material, name, position = [0, 0, 0], rotation = [0, 0, 0]) {
  const item = new THREE.Mesh(geometry, material);
  item.name = name;
  item.position.set(...position);
  item.rotation.set(...rotation);
  item.castShadow = true;
  item.receiveShadow = true;
  return item;
}

function cylinderBetween(a, b, radius, material, name, radialSegments = 14) {
  const start = new THREE.Vector3(...a);
  const end = new THREE.Vector3(...b);
  const direction = new THREE.Vector3().subVectors(end, start);
  const length = direction.length();
  const geometry = new THREE.CylinderGeometry(radius, radius, length, radialSegments, 1, false);
  const item = mesh(geometry, material, name);
  item.position.copy(start.clone().add(end).multiplyScalar(0.5));
  item.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction.clone().normalize());
  return item;
}

function loftedBody(name, stations, material, radialSegments = 24, topOnly = false) {
  const vertices = [];
  const indices = [];
  const rings = [];
  for (const station of stations) {
    const ring = [];
    for (let i = 0; i <= radialSegments; i += 1) {
      const theta = topOnly
        ? -Math.PI / 2 + (i / radialSegments) * Math.PI
        : (i / radialSegments) * Math.PI * 2;
      const y = station.y + station.ry * Math.cos(theta);
      const z = station.z + station.rz * Math.sin(theta);
      ring.push(vertices.length / 3);
      vertices.push(station.x, y, z);
    }
    rings.push(ring);
  }
  for (let r = 1; r < rings.length; r += 1) {
    for (let i = 0; i < radialSegments; i += 1) {
      const a = rings[r - 1][i];
      const b = rings[r - 1][i + 1];
      const c = rings[r][i + 1];
      const d = rings[r][i];
      indices.push(a, b, d, b, c, d);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return mesh(geometry, material, name);
}

function buildFuselage() {
  const group = new THREE.Group();
  group.name = "Fuselage";
  const stations = [
    { x: 0.47, y: -0.01, ry: 0.022, rz: 0.028, z: 0 },
    { x: 0.42, y: -0.01, ry: 0.052, rz: 0.072, z: 0 },
    { x: 0.32, y: -0.005, ry: 0.074, rz: 0.105, z: 0 },
    { x: 0.16, y: 0.0, ry: 0.082, rz: 0.124, z: 0 },
    { x: -0.02, y: 0.003, ry: 0.086, rz: 0.132, z: 0 },
    { x: -0.2, y: 0.002, ry: 0.08, rz: 0.12, z: 0 },
    { x: -0.34, y: -0.002, ry: 0.064, rz: 0.095, z: 0 },
    { x: -0.43, y: -0.008, ry: 0.04, rz: 0.06, z: 0 },
    { x: -0.46, y: -0.012, ry: 0.018, rz: 0.025, z: 0 },
  ];
  group.add(loftedBody("FuselageShell", stations, materials.carbon, 28));

  // Upper canopy/cowl with lighter carbon weave finish.
  const canopyStations = [
    { x: 0.34, y: 0.035, ry: 0.02, rz: 0.07, z: 0 },
    { x: 0.2, y: 0.058, ry: 0.038, rz: 0.102, z: 0 },
    { x: 0.0, y: 0.07, ry: 0.046, rz: 0.118, z: 0 },
    { x: -0.18, y: 0.058, ry: 0.038, rz: 0.105, z: 0 },
    { x: -0.33, y: 0.03, ry: 0.025, rz: 0.078, z: 0 },
    { x: -0.4, y: 0.0, ry: 0.014, rz: 0.045, z: 0 },
  ];
  group.add(loftedBody("Canopy", canopyStations, materials.carbonLight, 20, true));

  // Nose sensor bay + camera housing.
  group.add(mesh(new THREE.SphereGeometry(0.058, 24, 16), materials.carbonLight, "NoseBay", [0.43, -0.02, 0]));
  group.add(mesh(new THREE.SphereGeometry(0.034, 20, 14), materials.lens, "ForwardLensGlass", [0.478, -0.025, 0]));
  group.add(mesh(new THREE.TorusGeometry(0.034, 0.007, 10, 24), materials.darkMetal, "LensBezel", [0.482, -0.025, 0], [0, Math.PI / 2, 0]));
  group.add(mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.018, 16), materials.lens, "LidarWindow", [0.465, -0.085, 0]));
  group.add(mesh(new THREE.TorusGeometry(0.028, 0.004, 8, 20), materials.rubber, "NoseBumper", [0.415, -0.02, 0], [0, Math.PI / 2, 0]));

  // Cooling fins along the rear dorsal spine.
  for (let i = 0; i < 7; i += 1) {
    group.add(mesh(new THREE.BoxGeometry(0.012, 0.018, 0.075), materials.darkMetal, `CoolingFin_${i}`, [-0.2 - i * 0.028, 0.079 - i * 0.003, 0]));
  }
  // Side vents.
  for (const side of [-1, 1]) {
    for (let i = 0; i < 5; i += 1) {
      group.add(mesh(new THREE.BoxGeometry(0.07, 0.006, 0.016), materials.rubber, `SideVent_${side}_${i}`, [-0.08 - i * 0.06, -0.025, side * 0.112]));
    }
  }
  return group;
}

function buildBattery() {
  const group = new THREE.Group();
  group.name = "BatteryModule";
  group.add(mesh(new THREE.BoxGeometry(0.28, 0.065, 0.125), materials.battery, "BatteryPack", [-0.19, -0.042, 0]));
  group.add(mesh(new THREE.BoxGeometry(0.235, 0.008, 0.105), materials.darkMetal, "BatteryLid", [-0.19, -0.006, 0]));
  for (let i = 0; i < 5; i += 1) {
    group.add(mesh(new THREE.BoxGeometry(0.006, 0.02, 0.098), materials.darkMetal, `BatteryRib_${i}`, [-0.28 + i * 0.045, -0.074, 0]));
  }
  group.add(mesh(new THREE.BoxGeometry(0.012, 0.03, 0.07), materials.ledGreen, "BatteryStatusLED", [-0.05, -0.045, 0.067]));
  return group;
}

function buildGimbal() {
  const group = new THREE.Group();
  group.name = "CameraGimbal";
  group.position.set(0.24, -0.105, 0);
  group.add(mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.055, 14), materials.aluminum, "GimbalYawAxis", [0, 0.02, 0]));
  group.add(mesh(new THREE.BoxGeometry(0.045, 0.012, 0.13), materials.darkMetal, "GimbalYoke", [0, -0.015, 0]));
  group.add(mesh(new THREE.SphereGeometry(0.044, 20, 14), materials.carbonLight, "GimbalPod", [0.005, -0.055, 0]));
  group.add(mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.034, 18), materials.lens, "GimbalLens", [0.051, -0.055, 0], [0, 0, Math.PI / 2]));
  const lensRing = mesh(new THREE.TorusGeometry(0.025, 0.004, 8, 22), materials.copper, "GimbalLensRing", [0.069, -0.055, 0], [0, Math.PI / 2, 0]);
  group.add(lensRing);
  group.add(mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.03, 12), materials.rubber, "GimbalSideKnobL", [0.005, -0.055, 0.055], [Math.PI / 2, 0, 0]));
  group.add(mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.03, 12), materials.rubber, "GimbalSideKnobR", [0.005, -0.055, -0.055], [Math.PI / 2, 0, 0]));
  return group;
}

function propellerBladeGeometry(length = 0.265, width = 0.044, thickness = 0.0055) {
  const shape = new THREE.Shape();
  shape.moveTo(0.018, -width * 0.26);
  shape.lineTo(length * 0.25, -width * 0.44);
  shape.quadraticCurveTo(length * 0.7, -width * 0.52, length, -width * 0.13);
  shape.lineTo(length, width * 0.13);
  shape.quadraticCurveTo(length * 0.7, width * 0.5, length * 0.25, width * 0.46);
  shape.lineTo(0.018, width * 0.26);
  shape.closePath();
  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth: thickness,
    bevelEnabled: true,
    bevelThickness: 0.0015,
    bevelSize: 0.0012,
    bevelSegments: 1,
    curveSegments: 8,
  });
  geometry.translate(0, 0, -thickness / 2);
  geometry.rotateX(Math.PI / 2);
  geometry.rotateX(0.16);
  geometry.computeVertexNormals();
  return geometry;
}

const ROTOR_LAYOUT = [
  { label: "FR", position: [0.43, 0.03, 0.43], led: materials.ledRed, spin: 1 },
  { label: "FL", position: [0.43, 0.03, -0.43], led: materials.ledRed, spin: -1 },
  { label: "RR", position: [-0.43, 0.03, 0.43], led: materials.ledGreen, spin: -1 },
  { label: "RL", position: [-0.43, 0.03, -0.43], led: materials.ledGreen, spin: 1 },
];

function buildArmAndRotor(entry, index) {
  const [px, py, pz] = entry.position;
  const root = new THREE.Group();
  root.name = `RotorAssembly_${entry.label}`;
  const armStart = new THREE.Vector3(px > 0 ? 0.2 : -0.2, 0.0, pz > 0 ? 0.22 : -0.22);
  const armEnd = new THREE.Vector3(px, -0.015, pz);
  const direction = armEnd.clone().sub(armStart).normalize();
  // Paired carbon rods for a rigid truss look.
  const perp = new THREE.Vector3(-direction.z, 0, direction.x).normalize();
  for (const offset of [-0.014, 0.014]) {
    const start = armStart.clone().addScaledVector(perp, offset);
    const end = armEnd.clone().addScaledVector(perp, offset);
    root.add(cylinderBetween(start.toArray(), end.toArray(), 0.015, materials.carbon, `ArmRod_${entry.label}_${offset > 0 ? "A" : "B"}`, 12));
  }
  // Arm saddle clamps near the body and motor mount.
  for (const fraction of [0.18, 0.56, 0.9]) {
    const p = armStart.clone().lerp(armEnd, fraction);
    root.add(mesh(new THREE.BoxGeometry(0.055, 0.018, 0.058), materials.darkMetal, `ArmClamp_${entry.label}_${fraction}`, [p.x, p.y, p.z], [0, Math.atan2(direction.z, direction.x), 0]));
  }
  root.add(mesh(new THREE.CylinderGeometry(0.085, 0.078, 0.018, 24), materials.darkMetal, `MotorMount_${entry.label}`, [px, py - 0.01, pz]));
  // Motor housing with cooling ribs and copper windings peeking between rings.
  root.add(mesh(new THREE.CylinderGeometry(0.07, 0.075, 0.066, 24), materials.aluminum, `MotorBell_${entry.label}`, [px, py + 0.025, pz]));
  root.add(mesh(new THREE.CylinderGeometry(0.064, 0.064, 0.026, 24), materials.copper, `MotorWindings_${entry.label}`, [px, py - 0.012, pz]));
  for (let i = 0; i < 4; i += 1) {
    root.add(mesh(new THREE.TorusGeometry(0.072, 0.006, 8, 24), materials.darkMetal, `MotorRib_${entry.label}_${i}`, [px, py + 0.003 + i * 0.014, pz], [Math.PI / 2, 0, 0]));
  }
  root.add(mesh(new THREE.CylinderGeometry(0.026, 0.032, 0.028, 16), materials.darkMetal, `MotorShaft_${entry.label}`, [px, py + 0.07, pz]));
  root.add(mesh(new THREE.TorusGeometry(0.055, 0.008, 8, 24), entry.led, `RotorLED_${entry.label}`, [px, py - 0.03, pz], [Math.PI / 2, 0, 0]));

  // Spinning group: named Propeller_<label>, rotation around local Y at runtime.
  const propeller = new THREE.Group();
  propeller.name = `Propeller_${entry.label}`;
  propeller.position.set(px, py + 0.088, pz);
  propeller.userData = { spinDirection: entry.spin };
  propeller.add(mesh(new THREE.CylinderGeometry(0.027, 0.027, 0.025, 18), materials.darkMetal, `PropHub_${entry.label}`, [0, 0, 0]));
  propeller.add(mesh(new THREE.ConeGeometry(0.024, 0.04, 18), materials.aluminum, `PropNut_${entry.label}`, [0, 0.03, 0], [0, 0, 0]));
  const bladeGeometry = propellerBladeGeometry();
  for (let blade = 0; blade < 3; blade += 1) {
    const bladeMesh = mesh(bladeGeometry, materials.prop, `PropBlade_${entry.label}_${blade}`);
    bladeMesh.rotation.y = (blade / 3) * Math.PI * 2;
    propeller.add(bladeMesh);
  }
  root.add(propeller);

  // Small bolts on the motor mount.
  for (let b = 0; b < 4; b += 1) {
    const angle = (b / 4) * Math.PI * 2 + Math.PI / 4;
    root.add(mesh(new THREE.CylinderGeometry(0.007, 0.007, 0.012, 8), materials.aluminum, `MountBolt_${entry.label}_${b}`, [px + Math.cos(angle) * 0.065, py + 0.006, pz + Math.sin(angle) * 0.065]));
  }
  return { root, propeller, index };
}

function buildLandingGear() {
  const group = new THREE.Group();
  group.name = "LandingGear";
  for (const x of [-0.2, 0.2]) {
    for (const z of [-1, 1]) {
      const start = [x, -0.07, z * 0.075];
      const knee = [x + (x > 0 ? 0.05 : -0.05), -0.25, z * 0.19];
      const foot = [x, -0.285, z * 0.3];
      group.add(cylinderBetween(start, knee, 0.012, materials.carbon, `LandingStrut_${x}_${z}`, 10));
      group.add(cylinderBetween(knee, foot, 0.011, materials.carbon, `LandingBrace_${x}_${z}`, 10));
      group.add(mesh(new THREE.SphereGeometry(0.012, 10, 8), materials.aluminum, `StrutJoint_${x}_${z}`, knee));
    }
  }
  for (const z of [-1, 1]) {
    group.add(cylinderBetween([-0.3, -0.292, z * 0.3], [0.3, -0.292, z * 0.3], 0.016, materials.rubber, `SkidRail_${z}`, 12));
    for (const x of [-0.25, 0.25]) {
      group.add(mesh(new THREE.CylinderGeometry(0.017, 0.017, 0.035, 12), materials.rubber, `SkidFoot_${x}_${z}`, [x, -0.3, z * 0.3], [0, 0, Math.PI / 2]));
    }
  }
  return group;
}

function buildSensorsAndAntennas() {
  const group = new THREE.Group();
  group.name = "SensorsAndAntennas";
  group.add(mesh(new THREE.CylinderGeometry(0.058, 0.062, 0.018, 24), materials.darkMetal, "GNSSGroundPlane", [-0.02, 0.112, 0]));
  group.add(mesh(new THREE.CylinderGeometry(0.052, 0.052, 0.02, 24), materials.carbonLight, "GNSSPuck", [-0.02, 0.13, 0]));
  group.add(mesh(new THREE.CylinderGeometry(0.044, 0.044, 0.004, 24), materials.ledWhite, "GNSSStrobe", [-0.02, 0.142, 0]));
  // Telemetry antenna masts angled up/back.
  for (const side of [-1, 1]) {
    const base = [-0.34, 0.01, side * 0.065];
    const tip = [-0.46, 0.18, side * 0.115];
    group.add(cylinderBetween(base, tip, 0.006, materials.darkMetal, `AntennaMast_${side}`, 8));
    group.add(mesh(new THREE.SphereGeometry(0.012, 10, 8), materials.ledRed, `AntennaBeacon_${side}`, tip));
  }
  // Side-facing obstacle-avoidance sensors and strobes.
  for (const side of [-1, 1]) {
    group.add(mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.02, 14), materials.lens, `SideSensor_${side}`, [0.12, -0.004, side * 0.128], [Math.PI / 2, 0, 0]));
    group.add(mesh(new THREE.BoxGeometry(0.035, 0.012, 0.012), materials.ledWhite, `Strobe_${side}`, [-0.12, 0.085, side * 0.092]));
  }
  // Top quick-release latch and payload rail.
  group.add(mesh(new THREE.BoxGeometry(0.12, 0.012, 0.04), materials.aluminum, "PayloadRail", [0.02, 0.078, 0]));
  for (let i = 0; i < 3; i += 1) {
    group.add(mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.012, 10), materials.darkMetal, `RailBolt_${i}`, [0.065 - i * 0.045, 0.088, 0]));
  }
  return group;
}

const root = new THREE.Group();
root.name = "Quadcopter";
root.userData = {
  asset_license: "MIT",
  asset_author: "offcourse contributors",
  asset_provenance: "Procedural model generated by frontend/scripts/build-drone-glb.mjs; no third-party meshes/textures.",
  motor_semantics: "GLB nodes are geometry only; runtime animation spins propellers proportionally to normalized motor output telemetry (not RPM).",
};
root.add(buildFuselage());
root.add(buildBattery());
root.add(buildGimbal());
root.add(buildSensorsAndAntennas());
root.add(buildLandingGear());
const propellerNodes = [];
ROTOR_LAYOUT.forEach((entry, index) => {
  const { root: assembly, propeller } = buildArmAndRotor(entry, index);
  root.add(assembly);
  propellerNodes.push(propeller.name);
});

root.traverse((object) => {
  if (object.isMesh) {
    object.castShadow = true;
    object.receiveShadow = true;
    const geometry = object.geometry;
    if (geometry && !geometry.attributes.uv) {
      // No textures are used; keep PBR material factors only.
    }
  }
});

let meshCount = 0;
let triangleCount = 0;
const materialNames = new Set();
root.traverse((object) => {
  if (object.isMesh) {
    meshCount += 1;
    if (object.material?.name) materialNames.add(object.material.name);
    const geometry = object.geometry;
    if (geometry) {
      triangleCount += geometry.index ? geometry.index.count / 3 : geometry.attributes.position.count / 3;
    }
  }
});

function exportGlb() {
  return new Promise((resolvePromise, rejectPromise) => {
    const exporter = new GLTFExporter();
    exporter.parse(
      root,
      (result) => resolvePromise(result),
      (error) => rejectPromise(error),
      { binary: true, onlyVisible: true }
    );
  });
}

const arrayBuffer = await exportGlb();
if (!(arrayBuffer instanceof ArrayBuffer)) {
  throw new Error("GLTFExporter did not return a binary ArrayBuffer");
}
const bytes = Buffer.from(arrayBuffer);
writeFileSync(outGlb, bytes);

// Validate binary GLB header and JSON chunk content.
const magic = bytes.readUInt32LE(0);
const version = bytes.readUInt32LE(4);
const declaredLength = bytes.readUInt32LE(8);
if (magic !== 0x46546c67 || version !== 2 || declaredLength !== bytes.length) {
  throw new Error(`invalid GLB header: magic=${magic} version=${version} length=${declaredLength}/${bytes.length}`);
}
const jsonLength = bytes.readUInt32LE(12);
const jsonType = bytes.readUInt32LE(16);
if (jsonType !== 0x4e4f534a) throw new Error("GLB JSON chunk missing");
const gltf = JSON.parse(bytes.subarray(20, 20 + jsonLength).toString("utf8"));
const nodeNames = (gltf.nodes || []).map((node) => node.name);
for (const rotorName of propellerNodes) {
  if (!nodeNames.includes(rotorName)) {
    throw new Error(`rotor node missing from GLB: ${rotorName}`);
  }
}
if (nodeNames.includes("Quadcopter") === false) throw new Error("root Quadcopter node missing from GLB");
const sha256 = createHash("sha256").update(bytes).digest("hex");
const license = {
  asset: "quadcopter.glb",
  title: "Offcourse detailed quadcopter digital twin",
  author: "offcourse contributors",
  license: "MIT",
  license_url: "https://opensource.org/license/mit",
  copyright: `Copyright (c) ${new Date().getUTCFullYear()} offcourse contributors`,
  provenance: "Original procedural 3D model authored for this repository in frontend/scripts/build-drone-glb.mjs. No external meshes, textures, or third-party asset files are included.",
  generator: "frontend/scripts/build-drone-glb.mjs",
  generator_runtime: `Node ${process.version}; three@${THREE.REVISION}`,
  sha256,
  size_bytes: bytes.length,
  format: "glTF 2.0 binary (GLB)",
  pbr_materials: [...materialNames].sort(),
  rotor_nodes: propellerNodes,
  rotor_layout: Object.fromEntries(ROTOR_LAYOUT.map((entry) => [`Propeller_${entry.label}`, { position_m: entry.position, spin_direction: entry.spin }])),
  runtime_semantics: {
    motor_telemetry: "motor_1..motor_4 are normalized motor output (0..1), not RPM; blade spin speeds are visual animation proportional to those outputs.",
    coordinates: "Local model +X nominally forward; runtime maps east/north/altitude with X=East, Y=Altitude, Z=-North.",
  },
  statistics: {
    nodes: nodeNames.length,
    meshes: meshCount,
    triangles: Math.round(triangleCount),
    materials: materialNames.size,
  },
};
writeFileSync(outLicense, `${JSON.stringify(license, null, 2)}\n`);
console.log(`wrote ${outGlb} (${bytes.length} bytes, ${meshCount} meshes, ${Math.round(triangleCount)} triangles)`);
console.log(`rotor nodes: ${propellerNodes.join(", ")}`);
console.log(`sha256: ${sha256}`);
console.log(`wrote ${outLicense}`);
