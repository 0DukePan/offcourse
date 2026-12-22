import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { CameraMode } from "../types";
import type { SceneBounds, SceneVec3 } from "./geometry";
import { cameraAspectZoom, cameraStanceForMode, headingForwardScene } from "./geometry";

interface CameraRigProps {
  mode: CameraMode;
  dronePosition: SceneVec3 | null;
  droneHeadingDeg: number;
  bounds: SceneBounds;
  sessionKey: string;
}

function quaternionLookingAt(
  position: SceneVec3,
  lookAt: SceneVec3,
  up: SceneVec3,
): THREE.Quaternion {
  const matrix = new THREE.Matrix4();
  matrix.lookAt(
    new THREE.Vector3(...position),
    new THREE.Vector3(...lookAt),
    new THREE.Vector3(...up),
  );
  return new THREE.Quaternion().setFromRotationMatrix(matrix);
}

export default function CameraRig({
  mode,
  dronePosition,
  droneHeadingDeg,
  bounds,
  sessionKey,
}: CameraRigProps) {
  const camera = useThree((state) => state.camera);
  const size = useThree((state) => state.size);
  const controlsRef = useRef<any>(null);
  const [orbitActive, setOrbitActive] = useState(false);
  const initializedRef = useRef(false);
  const sessionRef = useRef(sessionKey);
  const modeRef = useRef<CameraMode>(mode);
  const currentModeRef = useRef<CameraMode>(mode);
  const transitioningRef = useRef(false);
  const transitionRef = useRef(0);
  const fromPositionRef = useRef(new THREE.Vector3());
  const fromQuaternionRef = useRef(new THREE.Quaternion());
  const dummyDesiredRef = useRef({
    position: new THREE.Vector3(),
    quaternion: new THREE.Quaternion(),
  });

  modeRef.current = mode;

  const computeStance = (targetMode: CameraMode) => {
    const forward = headingForwardScene(droneHeadingDeg);
    const drone = dronePosition ?? bounds.center;
    const zoom = cameraAspectZoom(size.width / Math.max(1, size.height));
    const stance = cameraStanceForMode(targetMode, drone, forward, bounds, zoom);
    dummyDesiredRef.current.position.set(...stance.position);
    dummyDesiredRef.current.quaternion.copy(
      quaternionLookingAt(stance.position, stance.lookAt, stance.up),
    );
    return dummyDesiredRef.current;
  };

  // New session: snap to an appropriate starting camera immediately.
  useLayoutEffect(() => {
    sessionRef.current = sessionKey;
    initializedRef.current = false;
    transitioningRef.current = false;
    currentModeRef.current = modeRef.current;
    setOrbitActive(false);
  }, [sessionKey]);

  // Mode change: smoothly transition from the current camera pose.
  useEffect(() => {
    if (!initializedRef.current) return;
    if (mode === currentModeRef.current) return;
    currentModeRef.current = mode;
    fromPositionRef.current.copy(camera.position);
    fromQuaternionRef.current.copy(camera.quaternion);
    transitionRef.current = 0;
    transitioningRef.current = true;
    setOrbitActive(false);
  }, [mode, camera]);

  useFrame((_state, delta) => {
    const dt = Math.min(Math.max(delta, 0.001), 0.05);
    if (!initializedRef.current) {
      const desired = computeStance(mode);
      camera.position.copy(desired.position);
      camera.quaternion.copy(desired.quaternion);
      if ((camera as THREE.PerspectiveCamera).isPerspectiveCamera) {
        camera.updateProjectionMatrix();
      }
      if (controlsRef.current) {
        controlsRef.current.target.set(bounds.center[0], bounds.center[1], bounds.center[2]);
        controlsRef.current.update?.();
      }
      initializedRef.current = true;
      if (mode === "orbit") setOrbitActive(true);
      return;
    }

    if (transitioningRef.current) {
      const desired = computeStance(mode);
      transitionRef.current = Math.min(1, transitionRef.current + dt / 0.85);
      const t = transitionRef.current;
      const eased = t * t * (3 - 2 * t);
      camera.position.lerpVectors(fromPositionRef.current, desired.position, eased);
      camera.quaternion.slerpQuaternions(fromQuaternionRef.current, desired.quaternion, eased);
      if (t >= 1) {
        transitioningRef.current = false;
        if (mode === "orbit") {
          if (controlsRef.current) {
            controlsRef.current.target.set(bounds.center[0], bounds.center[1], bounds.center[2]);
            controlsRef.current.update?.();
          }
          setOrbitActive(true);
        }
      }
      return;
    }

    if (mode === "orbit") {
      controlsRef.current?.update?.();
      return;
    }
    const desired = computeStance(mode);
    const damping = mode === "fpv" ? 11 : mode === "follow" ? 4.4 : 4.8;
    const alpha = 1 - Math.exp(-dt * damping);
    camera.position.lerp(desired.position, alpha);
    camera.quaternion.slerp(desired.quaternion, alpha);
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enabled={orbitActive}
      enableDamping
      dampingFactor={0.08}
      target={[bounds.center[0], bounds.center[1], bounds.center[2]]}
      minDistance={Math.max(12, bounds.span * 0.16)}
      maxDistance={Math.max(260, bounds.span * 4.2)}
      maxPolarAngle={Math.PI * 0.488}
      minPolarAngle={0.08}
    />
  );
}
