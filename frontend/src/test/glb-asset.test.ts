import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const root = process.cwd();
const glbUrl = resolve(root, "public/models/quadcopter.glb");
const licenseUrl = resolve(root, "public/models/quadcopter.license.json");
const indexUrl = resolve(root, "index.html");
const cssUrl = resolve(root, "src/styles.css");

interface GltfJson {
  asset: { version: string; generator?: string };
  nodes: Array<{ name?: string; mesh?: number; children?: number[]; extras?: { spinDirection?: number } }>;
  meshes: Array<{ name?: string; primitives: unknown[] }>;
  materials: Array<{ name?: string; pbrMetallicRoughness?: Record<string, unknown> }>;
  scenes: Array<{ nodes?: number[] }>;
}

function parseGlb(buffer: Buffer) {
  expect(buffer.subarray(0, 4).toString("ascii")).toBe("glTF");
  expect(buffer.readUInt32LE(4)).toBe(2);
  expect(buffer.readUInt32LE(8)).toBe(buffer.length);
  const jsonLength = buffer.readUInt32LE(12);
  expect(buffer.toString("ascii", 16, 20)).toBe("JSON");
  const json = JSON.parse(buffer.toString("utf8", 20, 20 + jsonLength)) as GltfJson;
  const binHeaderOffset = 20 + jsonLength;
  const binLength = buffer.readUInt32LE(binHeaderOffset);
  expect(buffer.toString("ascii", binHeaderOffset + 4, binHeaderOffset + 8)).toBe("BIN\u0000");
  expect(binHeaderOffset + 8 + binLength).toBe(buffer.length);
  return json;
}

describe("project-owned quadcopter GLB asset", () => {
  const buffer = readFileSync(glbUrl);
  const license = JSON.parse(readFileSync(licenseUrl, "utf8")) as {
    license: string;
    author: string;
    provenance: string;
    generator: string;
    sha256: string;
    size_bytes: number;
    rotor_nodes: string[];
    rotor_layout: Record<string, { position_m: number[]; spin_direction: number }>;
    pbr_materials: string[];
  };
  const json = parseGlb(buffer);

  it("has a committed MIT license record with checksum matching the checked-in binary", () => {
    expect(license.license).toBe("MIT");
    expect(license.author).toBeTruthy();
    expect(license.provenance).toContain("Original");
    expect(license.generator).toBe("frontend/scripts/build-drone-glb.mjs");
    expect(license.size_bytes).toBe(buffer.length);
    expect(createHash("sha256").update(buffer).digest("hex")).toBe(license.sha256);
  });

  it("is a valid glTF 2.0 binary with PBR materials and four named rotor nodes", () => {
    expect(json.asset.version).toBe("2.0");
    expect(json.meshes.length).toBeGreaterThan(50);
    expect(json.materials.length).toBeGreaterThanOrEqual(8);
    const materialNames = new Set(json.materials.map((material) => material.name));
    for (const name of license.pbr_materials) {
      expect(materialNames.has(name)).toBe(true);
    }
    expect(json.materials.every((material) => Boolean(material.pbrMetallicRoughness))).toBe(true);

    const nodesByName = new Map(json.nodes.map((node) => [node.name, node]));
    expect(license.rotor_nodes).toEqual(["Propeller_FR", "Propeller_FL", "Propeller_RR", "Propeller_RL"]);
    for (const rotor of license.rotor_nodes) {
      const node = nodesByName.get(rotor);
      expect(node, `missing rotor node ${rotor}`).toBeDefined();
      // Each propeller is an animated group node whose children carry the blade meshes.
      expect(node?.children?.length ?? 0).toBeGreaterThan(0);
      for (const childIndex of node!.children!) {
        const child = json.nodes[childIndex];
        expect(typeof child?.mesh).toBe("number");
        expect(json.meshes[child.mesh!].primitives.length).toBeGreaterThan(0);
      }
      expect(node?.extras?.spinDirection).toBe(license.rotor_layout[rotor].spin_direction);
    }
    expect(json.scenes.length).toBe(1);
  });

  it("does not reference external runtime assets in the HTML shell or CSS", () => {
    const html = readFileSync(indexUrl, "utf8");
    const css = readFileSync(cssUrl, "utf8");
    expect(html).not.toMatch(/https?:\/\//);
    expect(html).not.toMatch(/<script[^>]+src=["']https?:/i);
    expect(css).not.toMatch(/url\(\s*["']?https?:/i);
    expect(css).not.toMatch(/@import\s+(?:url\()?\s*["']?https?:/i);
  });
});
