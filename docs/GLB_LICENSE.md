# Quadcopter GLB asset license and provenance

The interactive 3D viewport in `frontend/` loads a project-owned digital-twin asset:

- **File:** `frontend/public/models/quadcopter.glb`
- **License record:** `frontend/public/models/quadcopter.license.json`
- **Modeling/generation script:** `frontend/scripts/build-drone-glb.mjs` (checked in)
- **Author / copyright:** offcourse contributors
- **License:** MIT (same as the repository; `Copyright (c) 2026 offcourse contributors`,
  <https://opensource.org/license/mit>)
- **Format:** glTF 2.0 binary (`.glb`)
- **SHA-256:** recorded in `quadcopter.license.json` and verified in
  `frontend/src/test/glb-asset.test.ts` against the binary on disk
- **Size:** 802,860 bytes (~0.8 MB), 178 nodes, 164 meshes, 18,660 triangles, 12 PBR materials

## Provenance

No external asset archive, stock mesh, texture pack, HDR environment or CDN download is included.
The GLB was procedurally authored for this repository in `build-drone-glb.mjs` using Node 22 and
`three` (188): it constructs an original detailed quadcopter airframe (carbon-fibre frame/arms, ESC
and battery pack, gimbal camera, motor mounts/bells/windings/shafts, four propellers, landing legs
and LEDs) and writes a standard glTF 2.0 binary with PBR metallic-roughness materials. The script
is deterministic; running `npm run build:glb` from `frontend/` regenerates the asset (the license
record checksum should be refreshed if the binary changes).

The committed license record contains the source script, generator runtime, SHA-256, material list,
rotor node layout, runtime semantics and node/mesh statistics. There is no unclear third-party
license: the only license is MIT for original project content.

## Runtime structure (validated by tests)

- The binary starts with the `glTF` magic, version 2, declared length matching the file size, a
  JSON chunk and a BIN chunk whose total length matches the GLB.
- Four named propeller group nodes are present: `Propeller_FR`, `Propeller_FL`, `Propeller_RR`,
  `Propeller_RL`. Each has child blade mesh nodes and a `spinDirection` extra (`+1`/`-1`) used by
  the UI animation.
- PBR metallic-roughness materials are present (e.g. `CarbonFiber_Weave`, `AnodizedAluminum`,
  `MotorCopper`, `PropellerComposite`, `CameraLensGlass`, `LED_Red`, `LED_Green`).

## Visual semantics and limitations

- `motor_1..motor_4` telemetry columns are **normalized motor output (0–1), not RPM**. Propeller
  rotation speed is a visualization proportional to normalized motor output (with a small visual
  floor so idle rotors still look alive when unpaused); it is not a measured RPM value.
- The drone model is a visualization layer only. It does not affect anomaly detection, scores or
  report metrics.
- The model is loaded locally from `/models/quadcopter.glb`; no external URL, HDR, font or CDN is
  used at runtime. Environment lighting is generated procedurally in Three.js via PMREM.
- The MIT license in `LICENSE` covers this asset and the generator script.
