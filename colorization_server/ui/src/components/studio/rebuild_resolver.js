import { computeSha256Hex } from './crypto_utils.js';

/**
 * Resolves the single target File object for rebuilding a selected gallery item.
 *
 * Rules:
 * 1. Prefer stored itemToRebuild.original_url.
 *    Fetch via HTTP, validate response (ok, image content-type, non-empty blob).
 *    If recordedDigest is present, verify fetched blob matches digest.
 * 2. Fallback to in-memory inputFiles ONLY when identity is proven:
 *    - Must match recorded input_sha256 digest via computeSha256Hex(file).
 *    - Never by filename alone when ambiguous, mismatching, or hash unrecorded.
 * 3. Strict guard: If identity cannot be proven, return an explicit actionable error.
 *    Never fall back to a whole folder / batch run, and never guess by unique filename!
 */
export async function resolveRebuildFile({
  itemToRebuild,
  inputMode,
  inputFiles = [],
  fetchBlobFn = async (url) => {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} ${resp.statusText}`);
    }
    const contentType = resp.headers.get('content-type') || '';
    if (contentType && !contentType.startsWith('image/') && !contentType.includes('octet-stream')) {
      throw new Error(`Invalid content-type: ${contentType} (expected image)`);
    }
    const blob = await resp.blob();
    if (!blob || blob.size === 0) {
      throw new Error('Received empty image response');
    }
    return blob;
  },
  computeDigestFn = computeSha256Hex
}) {
  if (!itemToRebuild) {
    return { error: 'No item selected for rebuild' };
  }

  const recordedDigest = itemToRebuild.run?.input_sha256 || '';
  const origUrl = itemToRebuild.original_url;
  let targetFile = null;

  // 1. Prefer stored original_url
  if (origUrl) {
    try {
      const blob = await fetchBlobFn(origUrl);
      if (blob && blob.size > 0) {
        if (recordedDigest) {
          const fetchedDigest = await computeDigestFn(blob);
          if (fetchedDigest !== recordedDigest) {
            throw new Error(`Digest mismatch for original image: expected ${recordedDigest.slice(0, 8)}, got ${fetchedDigest.slice(0, 8)}`);
          }
        }
        targetFile = new File([blob], itemToRebuild.name || 'rebuild_page.png', {
          type: blob.type || 'image/png'
        });
        return { targetFile };
      }
    } catch (err) {
      // Stored original_url failed or mismatched; fallback to proven in-memory files if available
      console.warn('Failed resolving from original_url, attempting in-memory verification:', err?.message || err);
    }
  }

  // 2. Fallback to in-memory inputFiles ONLY when identity is proven via recorded digest
  if (inputMode === 'files' && inputFiles.length > 0) {
    if (recordedDigest) {
      let sameNameMismatch = false;
      // Find candidate by computing digests of files
      for (const file of inputFiles) {
        try {
          const fileDigest = await computeDigestFn(file);
          if (fileDigest === recordedDigest) {
            targetFile = file;
            return { targetFile };
          }
          if (file.name === itemToRebuild.name) {
            sameNameMismatch = true;
          }
        } catch {
          // Continue checking next candidate
        }
      }
      if (sameNameMismatch) {
        return {
          error: `Cannot rebuild '${itemToRebuild.name}': in-memory file content has changed (SHA256 digest mismatch with original run).`
        };
      }
    } else {
      // No recorded digest available from run snapshot (legacy item without hash)
      // Filename alone cannot prove identity after changed input; refuse rather than guessing
      return {
        error: `Cannot rebuild '${itemToRebuild.name || 'selected page'}': original image hash was not recorded and stored original is unavailable. Cannot verify file identity without digest proof.`
      };
    }
  }

  // 3. Strict guard: If targetFile could not be resolved with proof, NEVER run full folder!
  return {
    error: `Cannot rebuild '${itemToRebuild.name || 'selected page'}': original image file unavailable or identity unverified. Please re-select the original image file.`
  };
}

/**
 * Resolves and cryptographically verifies the exact predecessor reference for a rebuilding item.
 *
 * Rules:
 * 1. If itemToRebuild recorded no references in run.refs_sha256:
 *    Returns { refFile: null } (no reference needed).
 * 2. If itemToRebuild recorded references in run.refs_sha256:
 *    - If multi-ref (recorded.length > 1):
 *      Returns explicit actionable error (multi-ref cannot be automatically resolved).
 *    - If single ref (recorded.length === 1):
 *      Finds candidate reference via:
 *      a) itemToRebuild.reference_url (or encoded reference_path / submitted.ref_path)
 *      b) Gallery items matching the recorded ref hash
 *      Fetches candidate bytes via fetchBlobFn.
 *      Computes SHA-256 of candidate bytes.
 *      Validates candidate SHA-256 === recorded SHA-256.
 *      If matched: returns { refFile: new File([blob], 'predecessor_ref.png', { type: blob.type || 'image/png' }) }
 *      If missing, fetch fails, or digest mismatch:
 *      Returns explicit actionable error telling user to select reference or run batch.
 * 3. Never infer predecessor solely from gallery position, name, or current output without digest proof!
 */
export async function resolvePredecessorReference({
  itemToRebuild,
  gallery = [],
  fetchBlobFn = async (url) => {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const blob = await resp.blob();
    if (!blob || blob.size === 0) throw new Error('Empty blob');
    return blob;
  },
  computeDigestFn = computeSha256Hex
}) {
  if (!itemToRebuild) return { refFile: null };

  const recordedRefs = itemToRebuild.run?.refs_sha256;
  if (!Array.isArray(recordedRefs) || recordedRefs.length === 0) {
    // No reference was consumed by this item originally
    return { refFile: null };
  }

  if (recordedRefs.length > 1) {
    return {
      refFile: null,
      error: `Cannot rebuild '${itemToRebuild.name}': multi-reference run cannot be automatically resolved. Please select a reference image in the sidebar or run a batch generation.`
    };
  }

  const expectedHash = recordedRefs[0];
  if (!expectedHash) {
    return {
      refFile: null,
      error: `Cannot rebuild '${itemToRebuild.name}': recorded reference hash is empty or unverified. Please select a reference image in the sidebar or run a batch generation.`
    };
  }

  // Candidate locator preference:
  // 1. Direct itemToRebuild.reference_url
  // 2. Encoded itemToRebuild.reference_path or submitted.ref_path
  // 3. Any item in gallery whose output/full_path matches reference_path
  const candidateUrls = new Set();
  if (itemToRebuild.reference_url) {
    candidateUrls.add(itemToRebuild.reference_url);
  }
  const refPath = itemToRebuild.reference_path || itemToRebuild.run?.submitted?.ref_path;
  if (refPath) {
    candidateUrls.add(`/api/media?path=${encodeURIComponent(refPath)}`);
  }

  // Also search gallery items that could be the predecessor, but ALWAYS verify digest
  for (const gItem of gallery) {
    if (gItem && gItem !== itemToRebuild) {
      if (refPath && (gItem.full_path === refPath || gItem.output === refPath) && gItem.url) {
        candidateUrls.add(gItem.url);
      }
    }
  }

  let lastErr = null;
  for (const url of candidateUrls) {
    try {
      const blob = await fetchBlobFn(url);
      if (blob && blob.size > 0) {
        const hash = await computeDigestFn(blob);
        if (hash === expectedHash) {
          const refFile = new File([blob], 'predecessor_ref.png', {
            type: blob.type || 'image/png'
          });
          return { refFile };
        } else {
          lastErr = `digest mismatch (expected ${expectedHash.slice(0, 8)}, got ${hash.slice(0, 8)})`;
        }
      }
    } catch (err) {
      lastErr = err?.message || String(err);
    }
  }

  return {
    refFile: null,

    error: `Cannot rebuild '${itemToRebuild.name}': original predecessor reference is unavailable or unverifiable${lastErr ? ` (${lastErr})` : ''}. Please select a matching reference image in the sidebar or run a batch generation.`
  };
}
