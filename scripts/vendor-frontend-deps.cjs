const fs = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const vendorDirectory = path.join(root, "static", "vendor");
const files = [
  [
    "node_modules/markdown-it/dist/browser/markdown-it.umd.min.js",
    "markdown-it.umd.min.js",
  ],
  ["node_modules/markdown-it/LICENSE", "markdown-it.LICENSE"],
  ["node_modules/dompurify/dist/purify.min.js", "purify.min.js"],
  ["node_modules/dompurify/LICENSE", "dompurify.LICENSE"],
  ["node_modules/dompurify/LICENSE-MPL", "dompurify.LICENSE-MPL"],
];

fs.mkdirSync(vendorDirectory, { recursive: true });

for (const [source, destination] of files) {
  fs.copyFileSync(
    path.join(root, source),
    path.join(vendorDirectory, destination),
  );
}
