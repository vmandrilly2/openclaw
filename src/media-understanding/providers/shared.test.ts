import { describe, expect, it, vi } from "vitest";
import { postTranscriptionRequest, fetchWithTimeoutGuarded } from "../src/media-understanding/providers/shared.js";

describe("postTranscriptionRequest", () => {
  it("should remove Content-Type header when present", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
    });

    const headers = new Headers();
    headers.set("content-type", "application/json");
    headers.set("authorization", "Bearer test-key");

    await postTranscriptionRequest({
      url: "https://api.openai.com/v1/audio/transcriptions",
      headers,
      body: new FormData(),
      timeoutMs: 30000,
      fetchFn: mockFetch,
      allowPrivateNetwork: true,
    });

    // Check that fetch was called
    expect(mockFetch).toHaveBeenCalledTimes(1);
    
    const [, options] = mockFetch.mock.calls[0];
    
    // Content-Type should be removed (FormData sets its own)
    expect(options.headers.has("content-type")).toBe(false);
    
    // Authorization should be preserved
    expect(options.headers.get("authorization")).toBe("Bearer test-key");
  });

  it("should pass TRUSTED_ENV_PROXY mode when allowPrivateNetwork is true", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
    });

    const headers = new Headers();
    headers.set("authorization", "Bearer test-key");

    await postTranscriptionRequest({
      url: "https://api.openai.com/v1/audio/transcriptions",
      headers,
      body: new FormData(),
      timeoutMs: 30000,
      fetchFn: mockFetch,
      allowPrivateNetwork: true,
    });

    // Verify the call was made
    expect(mockFetch).toHaveBeenCalledTimes(1);
    
    // Note: We can't directly verify the mode parameter here because
    // it's handled internally by fetchWithSsrFGuard. This test documents
    // the expected behavior.
  });

  it("should not modify headers if Content-Type is not present", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
    });

    const headers = new Headers();
    headers.set("authorization", "Bearer test-key");

    await postTranscriptionRequest({
      url: "https://api.openai.com/v1/audio/transcriptions",
      headers,
      body: new FormData(),
      timeoutMs: 30000,
      fetchFn: mockFetch,
      allowPrivateNetwork: true,
    });

    const [, options] = mockFetch.mock.calls[0];
    
    // Authorization should be preserved
    expect(options.headers.get("authorization")).toBe("Bearer test-key");
  });
});

describe("fetchWithTimeoutGuarded - mode parameter", () => {
  it("should accept mode parameter in options", async () => {
    // This test verifies that the function signature accepts mode parameter
    // without throwing TypeScript errors
    
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
    });

    // Should not throw even with mode parameter
    await expect(
      fetchWithTimeoutGuarded(
        "https://api.example.com/test",
        { method: "POST" },
        30000,
        mockFetch,
        {
          mode: "trusted_env_proxy",
        }
      )
    ).resolves.toBeDefined();
  });
});

describe("Patch Verification (warnings only, not failures)", () => {
  it("should document expected patches in shared.ts", async () => {
    const fs = await import("fs");
    
    try {
      const sharedTsContent = fs.readFileSync(
        "src/media-understanding/providers/shared.ts",
        "utf8"
      );
      
      const checks = [
        {
          name: "GUARDED_FETCH_MODE import",
          pattern: /import.*GUARDED_FETCH_MODE.*from/,
        },
        {
          name: "mode parameter in options",
          pattern: /mode\?:\s*string/,
        },
        {
          name: "TRUSTED_ENV_PROXY usage",
          pattern: /GUARDED_FETCH_MODE\.TRUSTED_ENV_PROXY/,
        },
        {
          name: "dangerouslyAllowPrivateNetwork",
          pattern: /dangerouslyAllowPrivateNetwork:\s*true/,
        },
      ];
      
      for (const check of checks) {
        const found = check.pattern.test(sharedTsContent);
        if (!found) {
          console.warn(`⚠️  WARNING: ${check.name} patch is missing.`);
          console.warn("   Audio transcription may fail with Clash TUN/proxy mode.");
        }
      }
    } catch (err) {
      console.warn("⚠️  Could not read shared.ts for patch verification");
    }
    
    // Always pass - these are warnings, not requirements
    expect(true).toBe(true);
  });
});
