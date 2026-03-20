# Audio Transcription Tests

This directory contains tests for the audio transcription functionality.

## Purpose

These tests verify that:
1. FormData is correctly constructed with all required parameters
2. Headers are properly handled (Content-Type removal for multipart)
3. SSRF bypass patches are present for Clash TUN/proxy mode

## Running the Tests

```bash
# Run all tests
pnpm test

# Run only audio transcription tests
pnpm test src/media-understanding/providers/openai/audio.test.ts
pnpm test src/media-understanding/providers/shared.test.ts

# Verify patches (warnings only)
node scripts/verify-audio-patches.mjs
```

## Patch Verification

The `verify-audio-patches.mjs` script checks that critical patches are present:

| Patch | Purpose |
|-------|---------|
| FormData from undici | Proper FormData serialization for multipart uploads |
| allowPrivate = true | Allow requests through Clash TUN/proxy (private IPs) |
| GUARDED_FETCH_MODE.TRUSTED_ENV_PROXY | Bypass SSRF checks for trusted proxy environments |
| Content-Type removal | Let FormData set its own multipart boundary |

**Important:** Missing patches generate **warnings**, not errors. This is because:
- Future OpenClaw versions may fix these issues natively
- The patches may become obsolete if the codebase evolves
- The tests document expected behavior without enforcing it

## Known Issues

### "you must provide a model parameter" Error

This error occurs when FormData is not properly serialized. The fix is to import `FormData` from `undici` instead of using the native Node.js FormData:

```typescript
import { FormData } from "undici";  // ✅ Correct
// NOT: const form = new FormData();  // ❌ Native FormData incompatible
```

### SSRF Blocked Error with Clash TUN

When using Clash VPN with TUN mode, requests may be blocked with:
```
Blocked: resolves to private/internal/special-use IP address
```

The fix requires using `TRUSTED_ENV_PROXY` mode in the SSRF guard.

## Test Coverage

- ✅ FormData construction with model parameter
- ✅ Default model fallback
- ✅ Language parameter inclusion
- ✅ Prompt parameter inclusion
- ✅ Content-Type header removal
- ✅ Authorization header preservation
- ✅ Error handling for HTTP 400/401/500
- ⚠️  Patch presence verification (warnings only)
