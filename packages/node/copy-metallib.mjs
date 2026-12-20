// Post-build step for `npm run build` / `npm run build:debug`.
//
// MLX locates its compiled Metal kernel library (`mlx.metallib`) at runtime
// by checking the absolute path baked in at compile time (the cargo build
// tree — absent on end-user machines) and then falling back to a path
// colocated with the loaded binary. The npm package must therefore ship
// `mlx.metallib` right next to `mlex.js.darwin-arm64.node`, or every load
// on a machine without the build tree fails with
// "Failed to load the default metallib".
//
// Cargo uses either build/mlex/<hash> or build/mlex-<hash>. Look only in
// the requested profile so a newer debug build can't leak into a release.

import { copyFileSync, existsSync, readdirSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const pkgDir = dirname(fileURLToPath(import.meta.url));
const targetDir = resolve(pkgDir, "../../target");

const profile = process.argv[2] ?? "release";
if (profile !== "debug" && profile !== "release") {
  throw new Error(`Unknown build profile: ${profile}`);
}
const candidates = [];
for (const profilePath of [
  targetDir,
  join(targetDir, "aarch64-apple-darwin"),
]) {
  const buildDir = join(profilePath, profile, "build");
  if (!existsSync(buildDir)) continue;

  const outputs = readdirSync(buildDir)
    .filter((name) => /^mlex-[0-9a-f]+$/.test(name))
    .map((name) => join(buildDir, name));
  const nested = join(buildDir, "mlex");
  if (existsSync(nested)) {
    for (const hash of readdirSync(nested)) outputs.push(join(nested, hash));
  }
  for (const output of outputs) {
    const metallib = join(output, "out", "lib", "mlx.metallib");
    if (existsSync(metallib)) {
      candidates.push({ path: metallib, mtime: statSync(metallib).mtimeMs });
    }
  }
}

if (candidates.length === 0) {
  console.error(
    `copy-metallib: no ${profile} mlx.metallib found under ${targetDir}`,
  );
  process.exit(1);
}

candidates.sort((a, b) => b.mtime - a.mtime);
const source = candidates[0].path;
const dest = join(pkgDir, "mlx.metallib");
copyFileSync(source, dest);
console.log(`copy-metallib: ${source} -> ${dest}`);
