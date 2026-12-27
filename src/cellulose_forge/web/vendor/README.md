# Vendored NGL browser asset

CelluloseForge vendors the self-contained NGL browser bundle so its loopback GUI
can visualize a completed structure without contacting a CDN.

- Project: NGL Viewer
- Version: 2.5.0
- License: MIT (see `NGL-LICENSE.txt`)
- Release archive: https://registry.npmjs.org/ngl/-/ngl-2.5.0.tgz
- Archive integrity (npm): `sha512-7pvmhCxBTBb9dxMVrqDMR4Lb2ijrXFckokM0z16vZ0pO36x+j5wV8fGJJQSAK4hpQEzpawk+BHu0bJAFSkXOCA==`
- Upstream `dist/ngl.js` SHA-256: `ceab08a04b246cd4ba799749fce0a822c370e34b7366a3c090530ea5e8d48507`

The vendored file is upstream `dist/ngl.js` with only its final
`sourceMappingURL` comment removed. The source map is not shipped and the GUI
must not make an unnecessary request for it. Record the resulting vendored
SHA-256 here whenever the version is updated.

Vendored `ngl.js` SHA-256: `899faaef030db03b9d57d9d70f049adde0e7eb4bac28881f7e28eb0127204511`
