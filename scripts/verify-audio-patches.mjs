#!/usr/bin/env node
/**
 * Audio Transcription Patch Verification Script
 * 
 * Purpose: Verify that critical patches for audio transcription are present.
 * These patches are required for audio transcription to work with Clash TUN/proxy mode.
 * 
 * Note: Missing patches generate WARNINGS (not errors) because:
 * - The source code may evolve and patches may become obsolete
 * - Future OpenClaw versions may fix these issues natively
 * - This is a compatibility check, not a strict requirement
 */

import { readFileSync, existsSync } from "fs";
import { join } from "path";

const SRC_DIR = process.argv[2] || "src";

const PATCHES = [
  {
    name: "FormData import from undici",
    file: "media-understanding/providers/openai/audio.ts",
    pattern: /import\s+\{\s*FormData\s*\}\s+from\s+["']undici["']/,
    reason: "Required for proper FormData serialization with undici's fetch",
  },
  {
    name: "allowPrivate = true in audio.ts",
    file: "media-understanding/providers/openai/audio.ts",
    pattern: /const\s+allowPrivate\s*=\s*true/,
    reason: "Required to allow requests through Clash TUN/proxy (private IPs)",
  },
  {
    name: "GUARDED_FETCH_MODE import",
    file: "media-understanding/providers/shared.ts",
    pattern: /import\s+.*\{\s*.*GUARDED_FETCH_MODE.*\}\s+from/,
    reason: "Required for TRUSTED_ENV_PROXY mode",
  },
  {
    name: "mode parameter in fetchWithTimeoutGuarded",
    file: "media-understanding/providers/shared.ts",
    pattern: /mode\?:\s*string/,
    reason: "Required to pass TRUSTED_ENV_PROXY mode to SSRF guard",
  },
  {
    name: "TRUSTED_ENV_PROXY usage",
    file: "media-understanding/providers/shared.ts",
    pattern: /GUARDED_FETCH_MODE\.TRUSTED_ENV_PROXY/,
    reason: "Required to bypass SSRF checks for proxy/TUN mode",
  },
  {
    name: "Content-Type header removal",
    file: "media-understanding/providers/shared.ts",
    pattern: /headers\.delete\(["']content-type["']\)/i,
    reason: "Required for FormData to set its own multipart boundary",
  },
];

function checkPatch(patch) {
  const filePath = join(SRC_DIR, patch.file);
  
  if (!existsSync(filePath)) {
    return {
      patch: patch.name,
      status: "FILE_NOT_FOUND",
      file: patch.file,
      message: `File not found: ${patch.file}`,
    };
  }

  const content = readFileSync(filePath, "utf8");
  const found = patch.pattern.test(content);

  return {
    patch: patch.name,
    status: found ? "OK" : "WARNING",
    file: patch.file,
    reason: patch.reason,
    message: found 
      ? `✅ ${patch.name} is present` 
      : `⚠️  ${patch.name} is MISSING - ${patch.reason}`,
  };
}

function main() {
  console.log("🔍 Audio Transcription Patch Verification");
  console.log("==========================================\n");
  
  const results = PATCHES.map(checkPatch);
  
  let okCount = 0;
  let warningCount = 0;
  let notFoundCount = 0;

  for (const result of results) {
    if (result.status === "OK") {
      okCount++;
      console.log(result.message);
    } else if (result.status === "WARNING") {
      warningCount++;
      console.log(result.message);
    } else {
      notFoundCount++;
      console.log(`❌ ${result.message}`);
    }
  }

  console.log("\n==========================================");
  console.log(`Summary: ${okCount} OK, ${warningCount} warnings, ${notFoundCount} files not found`);
  
  if (warningCount > 0) {
    console.log("\n⚠️  WARNINGS: Some patches are missing.");
    console.log("   Audio transcription may NOT work with Clash TUN/proxy mode.");
    console.log("   If transcription works without these patches, they may be obsolete.");
    console.log("\n   Exit code: 0 (warnings only, not failures)");
  }
  
  if (notFoundCount > 0) {
    console.log("\n❌ Some source files were not found. Check the SRC_DIR path.");
    process.exit(1);
  }

  // Always exit 0 because warnings are not failures
  process.exit(0);
}

main();
