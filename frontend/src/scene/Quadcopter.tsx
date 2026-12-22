import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import { useGLTF } from "@react-three/drei";
import * as THREE from "three";
import type { SceneVec3 } from "./geometry";
import { droneQuaternion } from "./geometry";

const ROTOR_MAP: Array<{ node: string; motorIndex: number; spin: number }> = [
  { node: "Propeller_FR", motorIndex: 0, spin: 1 },
  { node: "Propeller_FL", motorIndex: 1, spin: -1 },
  { node: "Propeller_RR", motorIndex: 2, spin: -1 },
  { node: "Propeller_RL", motorIndex: 3, spin: 1 },
];

interface QuadcopterProps {
  position: SceneVec3 | null;
  headingDeg: number;
  rollDeg: number;
  pitchDeg: number;
  motors: [number, number, number, number];
  paused: boolean;
  visible?: boolean;
  shadows?: boolean;
  alert?: boolean;
  scale?: number;
  onReady?: (info: { rotorNodes: number; meshes: number }) => void;
}

interface RotorRef {
  node: THREE.Object3D;
  motorIndex: number;
  spin: number;
}

export default function Quadcopter({
  position,
  headingDeg,
  rollDeg,
  pitchDeg,
  motors,
  paused,
  visible = true,
  shadows = true,
  alert = false,
  scale = 4.0,
  onReady,
}: QuadcopterProps) {
  const gltf = useGLTF("/models/quadcopter.glb");
  const clonedScene = useMemo(() => {
    const clone = gltf.scene.clone(true);
    clone.traverse((object) => {
      if ((object as THREE.Mesh).isMesh) {
        object.castShadow = shadows;
        object.receiveShadow = true;
      }
    });
    return clone;
  }, [gltf.scene, shadows]);

  const groupRef = useRef<THREE.Group>(null);
  const ringRef = useRef<THREE.Mesh>(null);
  const rotorsRef = useRef<RotorRef[]>([]);
  const targetPositionRef = useRef(new THREE.Vector3(...(position ?? [0, 0, 0])));
  const targetQuaternionRef = useRef(droneQuaternion(headingDeg, rollDeg, pitchDeg));
  const initializedRef = useRef(false);
  const motorsRef = useRef(motors);
  const pausedRef = useRef(paused);
  const reportedRef = useRef(false);

  motorsRef.current = motors;
  pausedRef.current = paused;

  useEffect(() => {
    const rotors: RotorRef[] = [];
    let meshes = 0;
    clonedScene.traverse((object) => {
      if ((object as THREE.Mesh).isMesh) meshes += 1;
    });
    for (const entry of ROTOR_MAP) {
      const node = clonedScene.getObjectByName(entry.node);
      if (node) {
        const spin = Number(node.userData?.spinDirection) || entry.spin;
        rotors.push({ node, motorIndex: entry.motorIndex, spin });
      }
    }
    rotorsRef.current = rotors;
    if (!reportedRef.current) {
      reportedRef.current = true;
      onReady?.({ rotorNodes: rotors.length, meshes });
    }
  }, [clonedScene, onReady]);

  useEffect(() => {
    if (!position) return;
    targetPositionRef.current.set(position[0], position[1], position[2]);
    targetQuaternionRef.current.copy(droneQuaternion(headingDeg, rollDeg, pitchDeg));
  }, [position, headingDeg, rollDeg, pitchDeg]);

  useFrame((state, delta) => {
    const group = groupRef.current;
    if (!group || !position) return;
    const dt = Math.min(delta, 0.05);
    const targetPos = targetPositionRef.current;
    const targetQuat = targetQuaternionRef.current;
    const jump = group.position.distanceTo(targetPos) > 80;
    if (!initializedRef.current || pausedRef.current || jump) {
      group.position.copy(targetPos);
      group.quaternion.copy(targetQuat);
      initializedRef.current = true;
    } else {
      const posAlpha = 1 - Math.exp(-dt * 9.5);
      const rotAlpha = 1 - Math.exp(-dt * 7.5);
      group.position.lerp(targetPos, posAlpha);
      group.quaternion.slerp(targetQuat, rotAlpha);
    }

    const output = motorsRef.current;
    for (const rotor of rotorsRef.current) {
      const value = Math.max(0, Math.min(1, Number(output[rotor.motorIndex] ?? 0)));
      if (!pausedRef.current) {
        // Visualization only: spin speed proportional to normalized motor output (0-1), never RPM.
        rotor.node.rotation.y += rotor.spin * (2.2 + value * 58) * dt;
      }
    }
    if (ringRef.current) {
      ringRef.current.rotation.z = state.clock.elapsedTime * 0.5;
      const pulse = 1 + Math.sin(state.clock.elapsedTime * 4) * 0.05;
      ringRef.current.scale.setScalar(pulse);
    }
  });

  if (!position) return null;

  return (
    <group
      ref={groupRef}
      name="quadcopter-digital-twin"
      position={position}
      scale={scale}
      visible={visible}
    >
      <primitive object={clonedScene} />
      <mesh position={[0, 0.95, 0]}>
        <cylinderGeometry args={[0.022, 0.022, 1.45, 8]} />
        <meshBasicMaterial color={alert ? "#ef4444" : "#22d3ee"} transparent opacity={0.34} depthWrite={false} />
      </mesh>
      <mesh ref={ringRef} position={[0, -0.36, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[0.98, 1.14, 44]} />
        <meshBasicMaterial
          color={alert ? "#ef4444" : "#22d3ee"}
          transparent
          opacity={0.72}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
    </group>
  );
}
