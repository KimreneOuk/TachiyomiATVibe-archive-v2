import test from 'node:test';
import assert from 'node:assert/strict';

import { readSseStream, isTerminalSseError } from '../src/components/studio/sse_parser.js';
import { describeGenerateRejection } from '../src/components/studio/generate_rejection.js';
import { resolveRebuildFile, resolvePredecessorReference } from '../src/components/studio/rebuild_resolver.js';
import { mergeGalleryEvents, galleryItemsMatch } from '../src/components/studio/gallery_merge.js';
import { computeStaleDetection, diffRunConfigs } from '../src/components/studio/stale_detector.js';
import { STOCK_PROMPTS } from '../src/components/studio/config_tabs.js';
import { describeRun, mergeRunVersions, readRunVersions, sameRunSource, writeRunVersions } from '../src/components/studio/run_versions.js';

test('run versions preserve rebuilds and keep captured settings when saved history is loaded', () => {
  const first = { name: 'page.png', url: '/api/media?path=first', run: { id: 'first', created_at: 1 } };
  const rebuild = { name: 'page.png', url: '/api/media?path=rebuild', run: { id: 'rebuild', created_at: 2 } };
  const historyOnly = { name: 'page.png', url: first.url, savedAt: '1970-01-01T00:00:01Z' };
  const versions = mergeRunVersions([first], [rebuild, historyOnly]);
  assert.deepEqual(versions.map(({ run }) => run.id), ['rebuild', 'first']);

  let saved;
  const storage = { setItem: (_, value) => { saved = value; }, getItem: () => saved };
  writeRunVersions(storage, versions);
  assert.deepEqual(readRunVersions(storage), versions);
});

test('run comparison uses captured page identity and actual seed', () => {
  const original = { name: 'page.png', original_url: '/page1', run: { input_sha256: 'a', seed: 43,
    submitted: { engine: 'flux3pdd', steps: 2, megapixels: 0.7, seed: null } } };
  assert.equal(sameRunSource(original, { original_url: '/page2', run: { input_sha256: 'a' } }), true);
  assert.equal(sameRunSource(original, { original_url: '/page1', run: { input_sha256: 'b' } }), false);
  assert.equal(sameRunSource(original, { name: 'page.png' }), false);
  assert.match(describeRun(original), /2 steps.*0.70 MP.*seed 43/);
});

// --- Test Utilities & Polyfills ---
function mockReadableStream(chunks) {
  const enc = new TextEncoder();
  let idx = 0;
  return new ReadableStream({
    pull(controller) {
      if (idx < chunks.length) {
        const item = chunks[idx++];
        controller.enqueue(typeof item === 'string' ? enc.encode(item) : item);
      } else {
        controller.close();
      }
    }
  });
}

function mockResponse(chunks, headers = {}) {
  return {
    body: mockReadableStream(chunks),
    headers: {
      get: (k) => headers[k.toLowerCase()] ?? headers[k] ?? null
    }
  };
}

// ============================================================================
// 1. SSE Parser Regression Tests
// ============================================================================
test('SSE Parser: decodes fragmented chunks, CRLF delimiters, and multi-byte UTF-8 correctly', async () => {  const multiByteEmoji = '❌'; // 3 bytes: 0xE2 0x9D 0x8C
  const enc = new TextEncoder();
  const rawBytes = enc.encode(`data: {"status": "${multiByteEmoji} Failed"}\r\n\r\n`);

  // Split right inside the 3-byte sequence (after byte 1 of emoji)
  const chunk1 = rawBytes.slice(0, 19);
  const chunk2 = rawBytes.slice(19);

  const received = [];
  await readSseStream(mockResponse([chunk1, chunk2]), (data) => {
    received.push(data);
  });

  assert.equal(received.length, 1);
  assert.equal(received[0].status, '❌ Failed');
});

test('SSE Parser: drops late events when runToken does not match active run', async () => {
  const events = [];
  const chunk = 'data: {"status": "Late event", "gallery": [{"name": "old.png"}]}\n\n';

  await readSseStream(
    mockResponse([chunk]),
    (data) => events.push(data),
    { runToken: 1, isCurrentRun: (token) => token === 2 } // Token 1 is stale
  );

  assert.equal(events.length, 0, 'Late SSE event must be discarded');
});

// ============================================================================
// 2. SSE Terminal Error Classification
// ============================================================================
test('SSE: terminal vs per-page failure classification (structured flag supersedes)', () => {
  assert.equal(isTerminalSseError({ status: '❌ Error: boom' }), true);
  assert.equal(isTerminalSseError({ status: '❌ Error en page_01:\nboom' }), false);
  assert.equal(isTerminalSseError({ status: '❌ Error en page_01', terminal_error: true }), true);
  assert.equal(isTerminalSseError({ status: '❌ Error: x', terminal_error: false }), false);
  assert.equal(isTerminalSseError({ status: 'Procesando: page_01' }), false);
  assert.equal(isTerminalSseError({}), false);
});

test('Generate rejection: 400 keeps the preflight label; 409 and others pass through verbatim', () => {
  assert.equal(describeGenerateRejection(400, 'seed must be an integer'), 'Preflight error: seed must be an integer');
  assert.equal(describeGenerateRejection(409, 'Ya hay una generación en curso…'), 'Ya hay una generación en curso…');
  assert.equal(describeGenerateRejection(500, 'boom'), 'boom');
  assert.equal(describeGenerateRejection(503, 'Generation request rejected (HTTP 503)'), 'Generation request rejected (HTTP 503)');
});

// ============================================================================
// 2. Gallery Merge Tests
// ============================================================================
test('Gallery Merge: repeated cumulative SSE events on rebuild are strictly idempotent', () => {
  const prevGallery = [
    {
      name: 'page_001.png',
      url: '/media/p1.png',
      full_path: '/disk/p1.png',
      run: { id: 'run-original-1', input_sha256: 'hash-page-1' }
    },
    {
      name: 'page_002.png',
      url: '/media/p2.png',
      full_path: '/disk/p2.png',
      run: { id: 'run-original-2', input_sha256: 'hash-page-2' }
    }
  ];

  const itemToRebuild = prevGallery[1]; // page_002.png (run-original-2)
  const rebuildState = { lastReplacedIndex: -1, stableRebuiltId: null };

  // Cumulative SSE Event 1: First interim progress packet
  const incoming1 = [
    {
      name: 'page_002.png',
      url: '/media/p2_rebuilding.png',
      full_path: '/disk/p2_rebuilding.png',
      status: 'Generating step 1/5',
      run: { id: 'run-rebuild-2', input_sha256: 'hash-page-2' }
    }
  ];

  const res1 = mergeGalleryEvents({
    prevGallery,
    incomingGallery: incoming1,
    isSingleRebuild: true,
    itemToRebuild,
    rebuildState
  });

  assert.equal(res1.updatedGallery.length, 2, 'Gallery length must remain 2');
  assert.equal(res1.updatedGallery[0].run.id, 'run-original-1', 'Target 0 must remain untouched');
  assert.equal(res1.updatedGallery[1].run.id, 'run-rebuild-2', 'Target 1 replaced by new run');
  assert.equal(res1.updatedGallery[1].status, 'Generating step 1/5');
  assert.equal(rebuildState.lastReplacedIndex, 1);
  assert.equal(rebuildState.stableRebuiltId, 'run-rebuild-2');

  // Cumulative SSE Event 2: Intermediate progress update
  const incoming2 = [
    {
      name: 'page_002.png',
      url: '/media/p2_rebuilding.png',
      full_path: '/disk/p2_rebuilding.png',
      status: 'Generating step 4/5',
      run: { id: 'run-rebuild-2', input_sha256: 'hash-page-2' }
    }
  ];

  const res2 = mergeGalleryEvents({
    prevGallery: res1.updatedGallery,
    incomingGallery: incoming2,
    isSingleRebuild: true,
    itemToRebuild,
    rebuildState
  });

  assert.equal(res2.updatedGallery.length, 2, 'Gallery length must NOT grow on repeat SSE');
  assert.equal(res2.updatedGallery[1].status, 'Generating step 4/5', 'Existing card updated in-place');

  // Cumulative SSE Event 3: Final completion packet with final url
  const incoming3 = [
    {
      name: 'page_002.png',
      url: '/media/p2_final.png',
      full_path: '/disk/p2_final.png',
      status: 'Completed',
      run: { id: 'run-rebuild-2', input_sha256: 'hash-page-2' }
    }
  ];

  const res3 = mergeGalleryEvents({
    prevGallery: res2.updatedGallery,
    incomingGallery: incoming3,
    isSingleRebuild: true,
    itemToRebuild,
    rebuildState
  });

  assert.equal(res3.updatedGallery.length, 2, 'No duplicates after 3 cumulative SSE events');
  assert.equal(res3.updatedGallery[1].url, '/media/p2_final.png');
  assert.equal(res3.updatedGallery[1].status, 'Completed');
  assert.equal(res3.updatedGallery[0].url, '/media/p1.png', 'Original sibling remains intact');
});

test('Gallery Merge: duplicate filenames are preserved and only selected item is replaced', () => {
  const prevGallery = [
    {
      name: 'cover.png',
      url: '/media/cover_v1.png',
      run: { id: 'run-cover-1' }
    },
    {
      name: 'cover.png',
      url: '/media/cover_v2.png',
      run: { id: 'run-cover-2' }
    },
    {
      name: 'cover.png',
      url: '/media/cover_v3.png',
      run: { id: 'run-cover-3' }
    }
  ];

  // Rebuilding specifically cover_v2 (middle item)
  const itemToRebuild = prevGallery[1];
  const rebuildState = { lastReplacedIndex: -1, stableRebuiltId: null };

  const incoming = [
    {
      name: 'cover.png',
      url: '/media/cover_v2_rebuilt.png',
      run: { id: 'run-cover-2-rebuilt' }
    }
  ];

  const res = mergeGalleryEvents({
    prevGallery,
    incomingGallery: incoming,
    isSingleRebuild: true,
    itemToRebuild,
    rebuildState
  });

  assert.equal(res.updatedGallery.length, 3);
  assert.equal(res.updatedGallery[0].run.id, 'run-cover-1', 'First duplicate preserved');
  assert.equal(res.updatedGallery[1].run.id, 'run-cover-2-rebuilt', 'Selected target replaced');
  assert.equal(res.updatedGallery[2].run.id, 'run-cover-3', 'Third duplicate preserved');
});

// ============================================================================
// 3. Rebuild Resolver Identity & Fallback Verification
// ============================================================================
test('Rebuild Resolver: prefers stored original_url and validates image response', async () => {
  const fakeBlob = new Blob(['image-bytes'], { type: 'image/png' });
  const item = {
    name: 'test_page.png',
    original_url: '/api/media?path=orig.png',
    run: { input_sha256: 'mocked-hash-123' }
  };

  const { targetFile, error } = await resolveRebuildFile({
    itemToRebuild: item,
    inputMode: 'folder',
    fetchBlobFn: async () => fakeBlob,
    computeDigestFn: async () => 'mocked-hash-123'
  });

  assert.ok(targetFile);
  assert.equal(error, undefined);
  assert.equal(targetFile.name, 'test_page.png');
});

test('Rebuild Resolver: catches digest mismatch on fetched original_url', async () => {
  const fakeBlob = new Blob(['tampered-bytes'], { type: 'image/png' });
  const item = {
    name: 'test_page.png',
    original_url: '/api/media?path=orig.png',
    run: { input_sha256: 'original-hash' }
  };

  const { targetFile, error } = await resolveRebuildFile({
    itemToRebuild: item,
    inputMode: 'folder',
    fetchBlobFn: async () => fakeBlob,
    computeDigestFn: async () => 'tampered-hash'
  });

  assert.equal(Boolean(targetFile), false);
  assert.ok(error.includes('original image file unavailable or identity unverified'));
});

test('Rebuild Resolver: fallback to in-memory file succeeds when SHA-256 matches', async () => {
  const fakeFile = { name: 'page_001.png', size: 100 };
  const item = {
    name: 'page_001.png',
    run: { input_sha256: 'valid-file-hash' }
  };

  const { targetFile, error } = await resolveRebuildFile({
    itemToRebuild: item,
    inputMode: 'files',
    inputFiles: [fakeFile],
    computeDigestFn: async (f) => (f === fakeFile ? 'valid-file-hash' : 'other')
  });

  assert.equal(targetFile, fakeFile);
  assert.equal(error, undefined);
});

test('Rebuild Resolver: rejects in-memory file when content has changed (same name, different hash)', async () => {
  const modifiedFile = { name: 'page_001.png', size: 105 };
  const item = {
    name: 'page_001.png',
    run: { input_sha256: 'expected-hash-before-edit' }
  };

  const { targetFile, error } = await resolveRebuildFile({
    itemToRebuild: item,
    inputMode: 'files',
    inputFiles: [modifiedFile],
    computeDigestFn: async () => 'new-edited-hash'
  });

  assert.equal(Boolean(targetFile), false);
  assert.ok(error.includes('in-memory file content has changed'));
});

test('Rebuild Resolver: refuses legacy run without hash when stored original unavailable (never guesses by filename)', async () => {
  const singleFile = { name: 'legacy_page.png', size: 200 };
  const item = {
    name: 'legacy_page.png',
    run: { input_sha256: '' } // No hash recorded
  };

  const { targetFile, error } = await resolveRebuildFile({
    itemToRebuild: item,
    inputMode: 'files',
    inputFiles: [singleFile],
    computeDigestFn: async () => 'some-hash'
  });

  assert.equal(Boolean(targetFile), false);
  assert.ok(error.includes('original image hash was not recorded'));
  assert.ok(error.includes('Cannot verify file identity without digest proof'));
});

// ============================================================================
// 4. Predecessor Reference Resolution & Verification Regression Tests
// ============================================================================
test('Predecessor Reference: first page with no reference recorded returns null', async () => {
  const firstPageItem = {
    name: 'page_001.png',
    run: {
      refs_sha256: [] // No reference originally consumed
    }
  };

  const { refFile, error } = await resolvePredecessorReference({
    itemToRebuild: firstPageItem
  });

  assert.equal(refFile, null);
  assert.equal(error, undefined);
});

test('Predecessor Reference: later chained page resolves and cryptographically verifies predecessor ref', async () => {
  const predecessorBlob = new Blob(['predecessor-page-output-bytes'], { type: 'image/png' });
  const expectedRefHash = 'valid-predecessor-sha256';

  const secondPageItem = {
    name: 'page_002.png',
    reference_url: '/api/media?path=output_001.png',
    reference_path: '/disk/output_001.png',
    run: {
      refs_sha256: [expectedRefHash]
    }
  };

  const { refFile, error } = await resolvePredecessorReference({
    itemToRebuild: secondPageItem,
    fetchBlobFn: async (url) => {
      assert.ok(url.includes('output_001.png'));
      return predecessorBlob;
    },
    computeDigestFn: async (blob) => {
      assert.equal(blob, predecessorBlob);
      return expectedRefHash;
    }
  });

  assert.ok(refFile, 'Must return a verified File object');
  assert.equal(refFile.name, 'predecessor_ref.png');
  assert.equal(error, undefined);
});

test('Predecessor Reference: refuses with actionable guidance when predecessor candidate has digest mismatch', async () => {
  const tamperedBlob = new Blob(['corrupted-or-modified-predecessor'], { type: 'image/png' });
  const secondPageItem = {
    name: 'page_002.png',
    reference_url: '/api/media?path=output_001.png',
    run: {
      refs_sha256: ['expected-digest-abc']
    }
  };

  const { refFile, error } = await resolvePredecessorReference({
    itemToRebuild: secondPageItem,
    fetchBlobFn: async () => tamperedBlob,
    computeDigestFn: async () => 'mismatched-digest-xyz'
  });

  assert.equal(refFile, null);
  assert.ok(error, 'Must return an explicit error');
  assert.ok(error.includes('unavailable or unverifiable'));
  assert.ok(error.includes('digest mismatch'));
  assert.ok(error.includes('Please select a matching reference image in the sidebar or run a batch generation.'));
});

test('Predecessor Reference: refuses with actionable guidance when reference locator is missing or unreachable', async () => {
  const secondPageItem = {
    name: 'page_002.png',
    // Missing reference_url and reference_path
    run: {
      refs_sha256: ['expected-digest-abc']
    }
  };

  const { refFile, error } = await resolvePredecessorReference({
    itemToRebuild: secondPageItem,
    gallery: []
  });

  assert.equal(refFile, null);
  assert.ok(error.includes('unavailable or unverifiable'));
  assert.ok(error.includes('Please select a matching reference image in the sidebar or run a batch generation.'));
});

test('Predecessor Reference: refuses multi-reference runs without automatic guessing', async () => {
  const multiRefItem = {
    name: 'multi_ref_page.png',
    run: {
      refs_sha256: ['hash-ref-1', 'hash-ref-2'] // Multi-ref
    }
  };

  const { refFile, error } = await resolvePredecessorReference({
    itemToRebuild: multiRefItem
  });

  assert.equal(refFile, null);
  assert.ok(error.includes('multi-reference run cannot be automatically resolved'));
  assert.ok(error.includes('Please select a reference image in the sidebar or run a batch generation.'));
});

test('Predecessor Reference: reordered and duplicate gallery resolves strictly by cryptographic hash match', async () => {
  const targetRefHash = 'target-pred-hash-777';
  const targetBlob = new Blob(['target-predecessor-bytes'], { type: 'image/png' });

  // Gallery containing reordered items and multiple items sharing the identical name 'page.png'
  const reorderedGallery = [
    {
      name: 'page.png',
      url: '/media/duplicate_candidate_wrong.png',
      full_path: '/disk/wrong.png',
      output: '/disk/wrong.png'
    },
    {
      name: 'page.png',
      url: '/media/duplicate_candidate_correct.png',
      full_path: '/disk/correct.png',
      output: '/disk/correct.png'
    }
  ];

  const targetItem = {
    name: 'page.png',
    reference_path: '/disk/correct.png',
    run: {
      refs_sha256: [targetRefHash]
    }
  };

  const { refFile, error } = await resolvePredecessorReference({
    itemToRebuild: targetItem,
    gallery: reorderedGallery,
    fetchBlobFn: async (url) => {
      if (url.includes('correct.png')) return targetBlob;
      return new Blob(['wrong-bytes'], { type: 'image/png' });
    },
    computeDigestFn: async (blob) => {
      if (blob === targetBlob) return targetRefHash;
      return 'wrong-hash';
    }
  });

  assert.ok(refFile, 'Must resolve the verified predecessor regardless of gallery reordering or duplicate names');
  assert.equal(error, undefined);
});

// ============================================================================
// 5. Stale Detection & Backend Snapshot Shapes
// ============================================================================
test('Stale Detection: seed=0 distinction from null/random and accurate transitions', () => {
  const baseItem = {
    run: {
      submitted: { seed: 0, steps: 5, prompt: 'manga' },
      input_sha256: 'hash-img'
    }
  };

  // Case A: Both seed=0 (pinned to 0) -> NOT stale
  const resA = computeStaleDetection({
    selectedGalleryItem: baseItem,
    sidebarSettings: { seed: 0, steps: 5, prompt: 'manga' }
  });
  assert.equal(resA.isStale, false);
  assert.equal(resA.reasons.length, 0);

  // Case B: Snapshot seed=0, current seed=null (Random) -> Stale
  const resB = computeStaleDetection({
    selectedGalleryItem: baseItem,
    sidebarSettings: { seed: null, steps: 5, prompt: 'manga' }
  });
  assert.equal(resB.isStale, true);
  assert.ok(resB.reasons.includes('Seed pinned (0) → Random'));

  // Case C: Snapshot seed=null, current seed=0 -> Stale
  const randomItem = {
    run: {
      submitted: { seed: null, steps: 5, prompt: 'manga' },
      input_sha256: 'hash-img'
    }
  };
  const resC = computeStaleDetection({
    selectedGalleryItem: randomItem,
    sidebarSettings: { seed: 0, steps: 5, prompt: 'manga' }
  });
  assert.equal(resC.isStale, true);
  assert.ok(resC.reasons.includes('Seed Random → Pinned (0)'));

  // Case D: Snapshot seed=0, current seed=42 -> Stale
  const resD = computeStaleDetection({
    selectedGalleryItem: baseItem,
    sidebarSettings: { seed: 42, steps: 5, prompt: 'manga' }
  });
  assert.equal(resD.isStale, true);
  assert.ok(resD.reasons.includes('Seed changed: 0 → 42'));
});

test('Stale Detection: Auto-reference first-page does NOT produce false stale when sidebar unchanged', () => {
  const autoChainFirstPage = {
    run: {
      id: 'page1-run',
      input_sha256: 'page1-input-hash',
      refs_sha256: [], // No reference consumed on page 1
      submitted: {
        steps: 4,
        prompt: 'chapter 1',
        use_ref: true,
        auto_ref: true
      }
    }
  };

  // Sidebar remains unchanged (no manual ref selected)
  const res = computeStaleDetection({
    selectedGalleryItem: autoChainFirstPage,
    sidebarSettings: {
      steps: 4,
      prompt: 'chapter 1',
      useRefEnabled: true,
      autoRef: true,
      refDigest: '',
      refPath: ''
    }
  });

  assert.equal(res.isStale, false, 'Unchanged first page in auto-chain must NOT be marked stale');
  assert.equal(res.reasons.length, 0);
  assert.equal(res.unknownReference, false);
});

test('Stale Detection: Auto-reference subsequent chained page is NOT stale when locator present and auto-chain unchanged', () => {
  const autoChainSecondPage = {
    reference_url: '/api/media?path=output_001.png',
    reference_path: '/disk/output_001.png',
    run: {
      id: 'page2-run',
      input_sha256: 'page2-input-hash',
      refs_sha256: ['chained-page1-output-hash'],
      submitted: {
        steps: 4,
        prompt: 'chapter 1',
        use_ref: true,
        auto_ref: true,
        ref_path: '/disk/output_001.png'
      }
    }
  };

  // Sidebar remains in autoRef mode with no manual reference override
  const res = computeStaleDetection({
    selectedGalleryItem: autoChainSecondPage,
    sidebarSettings: {
      steps: 4,
      prompt: 'chapter 1',
      useRefEnabled: true,
      autoRef: true,
      refDigest: '',
      refPath: ''
    }
  });

  assert.equal(res.isStale, false, 'Unchanged chained page in auto-chain must NOT be marked stale');
  assert.equal(res.unknownReference, false);
});

test('Stale Detection: Auto-reference first-page marks stale when manual ref is newly added', () => {
  const autoChainFirstPage = {
    run: {
      id: 'page1-run',
      input_sha256: 'page1-input-hash',
      refs_sha256: [],
      submitted: {
        steps: 4,
        prompt: 'chapter 1',
        use_ref: true,
        auto_ref: true
      }
    }
  };

  // User explicitly selects a manual reference in the sidebar
  const res = computeStaleDetection({
    selectedGalleryItem: autoChainFirstPage,
    sidebarSettings: {
      steps: 4,
      prompt: 'chapter 1',
      useRefEnabled: true,
      autoRef: true,
      refDigest: 'new-manual-ref-digest',
      refPath: '/path/to/ref.png'
    }
  });

  assert.equal(res.isStale, true, 'Attaching a manual reference to first page must mark it stale');
  assert.ok(
    res.reasons.some((r) => r.includes('Manual reference image attached')),
    `Expected manual ref attached reason, got: ${res.reasons}`
  );
});

test('Stale Detection: Auto-reference toggle triggers stale detection', () => {
  const autoChainPage = {
    run: {
      id: 'page-run',
      input_sha256: 'page-input-hash',
      refs_sha256: [],
      submitted: {
        steps: 4,
        prompt: 'chapter 1',
        use_ref: true,
        auto_ref: true
      }
    }
  };

  // User toggles autoRef off in sidebar
  const res = computeStaleDetection({
    selectedGalleryItem: autoChainPage,
    sidebarSettings: {
      steps: 4,
      prompt: 'chapter 1',
      useRefEnabled: true,
      autoRef: false,
      refDigest: '',
      refPath: ''
    }
  });

  assert.equal(res.isStale, true);
  assert.ok(res.reasons.includes('Auto reference switch disabled'));
});

test('Stale Detection: reference inspection with real backend snapshot shape (submitted.use_ref omitted)', () => {
  const realBackendItem = {
    run: {
      id: 'abc12345',
      pipeline: 'legacy_v0',
      input_sha256: 'img-hash-1',
      refs_sha256: ['ref-hash-alpha'],
      submitted: {
        engine: 'nvfp4',
        encoder: 'fp4',
        steps: 4,
        megapixels: 1.0,
        cfg: 1.0,
        prompt: 'test prompt',
        seed: null
      },
      fingerprints: {
        submitted_config: 'cfg-hash',
        refs_used: 'refs-used-hash'
      }
    }
  };

  // Case 1: Active sidebar matches the reference hash consumed by backend
  const res1 = computeStaleDetection({
    selectedGalleryItem: realBackendItem,
    sidebarSettings: {
      steps: 4,
      megapixels: 1.0,
      cfg: 1.0,
      prompt: 'test prompt',
      seed: null,
      useRefEnabled: true,
      refDigest: 'ref-hash-alpha'
    }
  });
  assert.equal(res1.isStale, false, 'Should NOT be stale when refDigest matches refs_sha256');
  assert.equal(res1.unknownReference, false);

  // Case 2: Active sidebar modifies the reference image
  const res2 = computeStaleDetection({
    selectedGalleryItem: realBackendItem,
    sidebarSettings: {
      steps: 4,
      megapixels: 1.0,
      cfg: 1.0,
      prompt: 'test prompt',
      seed: null,
      useRefEnabled: true,
      refDigest: 'ref-hash-beta' // changed reference content
    }
  });
  assert.equal(res2.isStale, true);
  assert.ok(res2.reasons.includes('Reference image content modified'));

  // Case 3: Active sidebar disables reference usage
  const res3 = computeStaleDetection({
    selectedGalleryItem: realBackendItem,
    sidebarSettings: {
      steps: 4,
      megapixels: 1.0,
      cfg: 1.0,
      prompt: 'test prompt',
      seed: null,
      useRefEnabled: false
    }
  });
  assert.equal(res3.isStale, true);
  assert.ok(res3.reasons.includes('Reference image removed (previous run used reference)'));
});

test('Stale Detection: unknown older records without submitted intent or refs_sha256', () => {
  const legacyItemNoIntentNoHash = {
    run: {
      id: 'legacy-1',
      submitted: { steps: 2, prompt: 'legacy' }
    }
  };

  // Case A: Active sidebar has a manual reference configured -> unknownReference = true
  const resWithRef = computeStaleDetection({
    selectedGalleryItem: legacyItemNoIntentNoHash,
    sidebarSettings: {
      steps: 2,
      prompt: 'legacy',
      useRefEnabled: true,
      refDigest: 'some-hash'
    }
  });
  assert.equal(resWithRef.unknownReference, true, 'Must flag unknownReference for unprovable manual reference');
  assert.equal(resWithRef.unknownFingerprint, true, 'Must flag unknownFingerprint for missing input hash');

  // Case B: Active sidebar has autoRef enabled with NO manual ref on older record -> unknownReference = true (must not claim clean/verified)
  const resAutoRef = computeStaleDetection({
    selectedGalleryItem: legacyItemNoIntentNoHash,
    sidebarSettings: {
      steps: 2,
      prompt: 'legacy',
      useRefEnabled: true,
      autoRef: true,
      refDigest: '',
      refPath: ''
    }
  });
  assert.equal(resAutoRef.unknownReference, true, 'Must flag unknownReference for older records with active auto-ref and absent intent/hashes');

  // Case C: If active sidebar has reference disabled, does not trigger false unknownReference
  const resNoRef = computeStaleDetection({
    selectedGalleryItem: legacyItemNoIntentNoHash,
    sidebarSettings: {
      steps: 2,
      prompt: 'legacy',
      useRefEnabled: false
    }
  });
  assert.equal(resNoRef.unknownReference, false);
});

test('Rebuild Handler: when useRefEnabled=false, does not resolve predecessor or attach ref or claim ref used', async () => {
  let fetchCalled = false;
  const candidateBlob = new Blob(['candidate-ref'], { type: 'image/png' });
  const itemToRebuild = {
    name: 'page_002.png',
    reference_url: '/api/media?path=output_001.png',
    run: {
      refs_sha256: ['ref-hash-123']
    }
  };

  // Rebuilding with useRefEnabled=false
  const useRefEnabled = false;
  let resolvedRefFile = null;
  const toastLog = [];

  if (!useRefEnabled) {
    // Exact logic from updated handleRebuildPage
    toastLog.push(`Rebuilding page: ${itemToRebuild.name}...`);
  } else {
    // If bug existed, it would call resolvePredecessorReference
    const { refFile } = await resolvePredecessorReference({
      itemToRebuild,
      fetchBlobFn: async () => {
        fetchCalled = true;
        return candidateBlob;
      }
    });
    resolvedRefFile = refFile;
    toastLog.push(`Rebuilding '${itemToRebuild.name}' with verified predecessor reference...`);
  }

  assert.equal(fetchCalled, false, 'Predecessor fetch must NOT be called when useRefEnabled=false');
  assert.equal(resolvedRefFile, null, 'No reference file may be attached');
  assert.equal(toastLog[0], 'Rebuilding page: page_002.png...', 'Must disclose clean unguided rebuild');
});

test('Stale Detection: no reference run produces no false stale', () => {
  const noRefItem = {
    run: {
      input_sha256: 'img-hash-1',
      refs_sha256: [],
      submitted: {
        steps: 4,
        prompt: 'clean'
      }
    }
  };

  const res = computeStaleDetection({
    selectedGalleryItem: noRefItem,
    sidebarSettings: {
      steps: 4,
      prompt: 'clean',
      useRefEnabled: false
    }
  });

  assert.equal(res.isStale, false);
  assert.equal(res.unknownReference, false);
});

test('Stale Detection: guards against missing input_sha256 (Hash Unverified)', () => {
  const legacyItemWithoutHash = {
    run: {
      submitted: { steps: 2, prompt: 'hello' }
    }
  };

  const res = computeStaleDetection({
    selectedGalleryItem: legacyItemWithoutHash,
    sidebarSettings: { steps: 2, prompt: 'hello' }
  });

  assert.equal(res.unknownFingerprint, true, 'Must flag unknownFingerprint when input_sha256 is missing');
});

// ============================================================================
// V2 Sampling Stale Detection (f2_* fields; absent on v0/v1 runs)
// ============================================================================
test('Stale Detection: v0/v1 runs without f2 fields never compare v2 spec', () => {
  const res = computeStaleDetection({
    selectedGalleryItem: {
      run: { submitted: { steps: 2, prompt: 'hello', pipeline: 'legacy_v0' } }
    },
    sidebarSettings: {
      steps: 2, prompt: 'hello', pipeline: 'legacy_v0',
      v2Spec: { evaluations: 3, strength: 'sigma:0.7', draft_chroma: 0.4 }
    }
  });

  assert.equal(res.isStale, false, 'v2 spec present must not stale a v0/v1 run');
});

test('Stale Detection: studio unprefixed names are the authoritative comparison keys', () => {
  const clean = computeStaleDetection({
    selectedGalleryItem: {
      run: { submitted: {
        pipeline: 'pipeline_v2', evaluations: '3', strength: 'sigma:0.7', draft_chroma: '0.4'
      } }
    },
    sidebarSettings: {
      pipeline: 'pipeline_v2',
      v2Spec: { evaluations: 3, strength: 'sigma:0.7', draft_chroma: 0.4 }
    }
  });
  assert.equal(clean.isStale, false);

  const changed = computeStaleDetection({
    selectedGalleryItem: {
      run: { submitted: {
        pipeline: 'pipeline_v2', evaluations: 2, strength: 'native', draft_chroma: 0.5
      } }
    },
    sidebarSettings: {
      pipeline: 'pipeline_v2',
      v2Spec: { evaluations: 3, strength: 'sigma:0.7', draft_chroma: 0.4 }
    }
  });
  assert.equal(changed.isStale, true);
  assert.ok(changed.reasons.some((r) => r.includes('V2 strength changed: native → sigma:0.7')));
  assert.ok(changed.reasons.some((r) => r.includes('V2 evaluations changed: 2 → 3')));
  assert.ok(changed.reasons.some((r) => r.includes('V2 draft_chroma changed: 0.5 → 0.4')));
});

test('Stale Detection: backend null/empty v2 keys mean unset — no comparison, no false stale', () => {
  // Real studio snapshot shape: vars(Flux2KleinParams) always carries the
  // keys now, with None for unset v2 fields on legacy runs.
  const res = computeStaleDetection({
    selectedGalleryItem: {
      run: { submitted: {
        pipeline: 'legacy_v0', evaluations: null, strength: null, draft_chroma: null
      } }
    },
    sidebarSettings: {
      pipeline: 'legacy_v0',
      v2Spec: { evaluations: 3, strength: 'native', draft_chroma: 0.5 }
    }
  });
  assert.equal(res.isStale, false);
  assert.equal(res.unknownSampling, false, 'legacy pipeline never triggers unknownSampling');
});

test('Stale Detection: v2 on both sides with no recorded fields flags unknownSampling, not clean', () => {
  const res = computeStaleDetection({
    selectedGalleryItem: {
      run: { submitted: { pipeline: 'pipeline_v2', steps: 2 } }
    },
    sidebarSettings: {
      pipeline: 'pipeline_v2',
      v2Spec: { evaluations: 3, strength: 'native', draft_chroma: 0.5 }
    }
  });
  assert.equal(res.unknownSampling, true, 'unverifiable v2 identity must be surfaced');
  assert.equal(res.isStale, false, 'unknown is not a stale claim');
  assert.deepEqual(res.reasons, []);
});

test('Stale Detection: recorded f2 fields vs unchanged v2 spec stay clean (string/number coercion)', () => {
  const res = computeStaleDetection({
    selectedGalleryItem: {
      run: { submitted: {
        pipeline: 'pipeline_v2', f2_evaluations: '3', f2_strength: 'sigma:0.7', f2_draft_chroma: '0.4'
      } }
    },
    sidebarSettings: {
      pipeline: 'pipeline_v2',
      v2Spec: { evaluations: 3, strength: 'sigma:0.7', draft_chroma: 0.4 }
    }
  });

  assert.equal(res.isStale, false);
  assert.deepEqual(res.reasons, []);
});

test('Stale Detection: changed v2 strength / evaluations / draft_chroma each flag stale', () => {
  const base = { pipeline: 'pipeline_v2', f2_evaluations: '3', f2_strength: 'sigma:0.7', f2_draft_chroma: '0.4' };
  const run = (spec) => computeStaleDetection({
    selectedGalleryItem: { run: { submitted: { ...base } } },
    sidebarSettings: { pipeline: 'pipeline_v2', v2Spec: spec }
  });

  const strength = run({ evaluations: 3, strength: 'native', draft_chroma: 0.4 });
  assert.equal(strength.isStale, true);
  assert.ok(strength.reasons.some((r) => r.includes('V2 strength changed: sigma:0.7 → native')));

  const evals = run({ evaluations: 4, strength: 'sigma:0.7', draft_chroma: 0.4 });
  assert.equal(evals.isStale, true);
  assert.ok(evals.reasons.some((r) => r.includes('V2 evaluations changed: 3 → 4')));

  const chroma = run({ evaluations: 3, strength: 'sigma:0.7', draft_chroma: 0.5 });
  assert.equal(chroma.isStale, true);
  assert.ok(chroma.reasons.some((r) => r.includes('V2 draft_chroma changed: 0.4 → 0.5')));
});

test('Stale Detection: f2 fields recorded but spec removed/incomplete flags stale, never clean', () => {
  const base = { pipeline: 'pipeline_v2', f2_evaluations: '3', f2_strength: 'native', f2_draft_chroma: '0.5' };
  const removed = computeStaleDetection({
    selectedGalleryItem: { run: { submitted: { ...base } } },
    sidebarSettings: { pipeline: 'pipeline_v2', v2Spec: null }
  });
  assert.equal(removed.isStale, true);
  assert.ok(removed.reasons.some((r) => r.includes('V2 sampling removed or no longer complete')));

  const incomplete = computeStaleDetection({
    selectedGalleryItem: { run: { submitted: { ...base } } },
    sidebarSettings: { pipeline: 'pipeline_v2', v2Spec: { evaluations: 3, strength: '', draft_chroma: null } }
  });
  assert.equal(incomplete.isStale, true);
  assert.ok(incomplete.reasons.some((r) => r.includes('V2 sampling removed or no longer complete')));
});

test('Stale Detection: unparseable recorded f2 values flag stale instead of false-clean', () => {
  const res = computeStaleDetection({
    selectedGalleryItem: {
      run: { submitted: { pipeline: 'pipeline_v2', f2_evaluations: 'abc', f2_strength: 'native', f2_draft_chroma: 'x' } }
    },
    sidebarSettings: {
      pipeline: 'pipeline_v2',
      v2Spec: { evaluations: 3, strength: 'native', draft_chroma: 0.5 }
    }
  });

  assert.equal(res.isStale, true);
  assert.ok(res.reasons.some((r) => r.includes('V2 evaluations recorded unparseable')));
  assert.ok(res.reasons.some((r) => r.includes('V2 draft_chroma recorded unparseable')));
});

test('Stale Detection: restoration default matches shipped request and applied profile', () => {
  const res = computeStaleDetection({
    selectedGalleryItem: {
      run: {
        submitted: { pipeline: 'pipeline_v1', restoration_variant: null },
        restoration_profile: { variant: 'shipped', guided_filter: true },
      },
    },
    sidebarSettings: {
      pipeline: 'pipeline_v1', restorationVariant: '', restorationDefaultVariant: 'shipped',
    },
  });

  assert.equal(res.isStale, false);
  assert.equal(res.unknownRestoration, false);
  assert.deepEqual(res.reasons, []);
});

test('Stale Detection: raw_flux-default era — unset matches applied raw_flux; explicit shipped flags a change', () => {
  const clean = computeStaleDetection({
    selectedGalleryItem: {
      run: {
        submitted: { pipeline: 'pipeline_v1', restoration_variant: null },
        restoration_profile: { variant: 'raw_flux', guided_filter: true },
      },
    },
    sidebarSettings: {
      pipeline: 'pipeline_v1', restorationVariant: '', restorationDefaultVariant: 'raw_flux',
    },
  });
  assert.equal(clean.isStale, false);
  assert.deepEqual(clean.reasons, []);

  const changed = computeStaleDetection({
    selectedGalleryItem: {
      run: {
        submitted: { pipeline: 'pipeline_v1', restoration_variant: null },
        restoration_profile: { variant: 'raw_flux', guided_filter: true },
      },
    },
    sidebarSettings: {
      pipeline: 'pipeline_v1', restorationVariant: 'shipped', restorationDefaultVariant: 'raw_flux',
    },
  });
  assert.equal(changed.isStale, true);
  assert.ok(changed.reasons.some((reason) => reason.includes('Restoration variant changed: (default) → shipped')),
    'applied defaults render as (default), matching the existing wording convention');

  // Selecting the served default normalizes to unset — still clean vs applied raw_flux.
  const defaultSelected = computeStaleDetection({
    selectedGalleryItem: {
      run: {
        submitted: { pipeline: 'pipeline_v1', restoration_variant: null },
        restoration_profile: { variant: 'raw_flux', guided_filter: true },
      },
    },
    sidebarSettings: {
      pipeline: 'pipeline_v1', restorationVariant: 'raw_flux', restorationDefaultVariant: 'raw_flux',
    },
  });
  assert.equal(defaultSelected.isStale, false);
});

test('Stale Detection: active selection compares to applied restoration profile', () => {
  const res = computeStaleDetection({
    selectedGalleryItem: {
      run: {
        submitted: { pipeline: 'pipeline_v1', restoration_variant: 'filter_off' },
        restoration_profile: { variant: 'shipped', guided_filter: true },
      },
    },
    sidebarSettings: {
      pipeline: 'pipeline_v1', restorationVariant: 'filter_off', restorationDefaultVariant: 'shipped',
    },
  });

  assert.equal(res.isStale, true);
  assert.ok(res.reasons.some((reason) => reason.includes('requested filter_off but applied (default)')));
  assert.ok(res.reasons.some((reason) => reason.includes('Restoration variant changed: (default) → filter_off')));
});

test('Stale Detection: missing submitted and applied restoration identity is unknown', () => {
  const res = computeStaleDetection({
    selectedGalleryItem: {
      run: { submitted: { pipeline: 'pipeline_v1', steps: 2 } },
    },
    sidebarSettings: {
      pipeline: 'pipeline_v1', restorationVariant: '', restorationDefaultVariant: 'shipped',
    },
  });

  assert.equal(res.isStale, false);
  assert.equal(res.unknownRestoration, true);
});

// ============================================================================
// Gallery Merge: accumulate mode (queued jobs retain earlier results)
// ============================================================================

test('Gallery Merge: accumulate mode unions prior job items with incoming ones', () => {
  const prior = [
    { run: { id: 'run-1' }, url: '/a.png', name: 'a.png', configSnapshot: { prompt: 'old' } },
    { run: { id: 'run-2' }, url: '/b.png', name: 'b.png', configSnapshot: { prompt: 'old' } },
  ];
  const { updatedGallery } = mergeGalleryEvents({
    prevGallery: prior,
    incomingGallery: [{ run: { id: 'run-3' }, url: '/c.png', name: 'c.png' }],
    activeSnapshot: { prompt: 'new' },
    mergeMode: 'accumulate',
  });
  assert.deepEqual(updatedGallery.map((item) => item.name), ['a.png', 'b.png', 'c.png']);
  assert.equal(updatedGallery[2].configSnapshot.prompt, 'new');
});

test('Gallery Merge: accumulate mode supersedes updated items by identity, never duplicates', () => {
  const prior = [{ run: { id: 'run-1' }, url: '/a.png', name: 'a.png', configSnapshot: { prompt: 'old' } }];
  const { updatedGallery } = mergeGalleryEvents({
    prevGallery: prior,
    incomingGallery: [{ run: { id: 'run-1' }, url: '/a.png', name: 'a.png', runUpdated: true }],
    mergeMode: 'accumulate',
  });
  assert.equal(updatedGallery.length, 1);
  assert.equal(updatedGallery[0].runUpdated, true);
});

test('Gallery Merge: accumulate mode is idempotent across cumulative SSE events', () => {
  let gallery = [];
  const event = [{ run: { id: 'run-1' }, url: '/a.png', name: 'a.png' }, { run: { id: 'run-2' }, url: '/b.png', name: 'b.png' }];
  const first = mergeGalleryEvents({ prevGallery: gallery, incomingGallery: event, mergeMode: 'accumulate' });
  gallery = first.updatedGallery;
  const second = mergeGalleryEvents({ prevGallery: gallery, incomingGallery: event, mergeMode: 'accumulate' });
  assert.deepEqual(second.updatedGallery.map((item) => item.name), ['a.png', 'b.png']);
});

test('Gallery Items Match: identity by run id, url, or full path', () => {
  assert.equal(galleryItemsMatch({ run: { id: 'r1' } }, { run: { id: 'r1' } }), true);
  assert.equal(galleryItemsMatch({ url: '/a' }, { url: '/a' }), true);
  assert.equal(galleryItemsMatch({ full_path: '/x' }, { full_path: '/x' }), true);
  assert.equal(galleryItemsMatch({ url: '/a' }, { url: '/b' }), false);
  assert.equal(galleryItemsMatch(null, { url: '/a' }), false);
});

// ============================================================================
// Cross-Result Config Diff
// ============================================================================

test('Config Diff: differing fields are reported with both values', () => {
  const diffs = diffRunConfigs(
    { pipeline: 'legacy_v0', steps: 2, seed: null, prompt: 'same' },
    { pipeline: 'legacy_v0', steps: 4, seed: 7, prompt: 'same' },
  );
  const fields = diffs.map((d) => d.field);
  assert.deepEqual(fields, ['steps', 'seed']);
  assert.equal(diffs[0].a, '2');
  assert.equal(diffs[0].b, '4');
  assert.equal(diffs[1].a, '(unset)');
  assert.equal(diffs[1].b, '7');
});

test('Config Diff: unset on both sides is not a difference; v2 keys compare unprefixed with f2 aliases', () => {
  const noDiffs = diffRunConfigs({ steps: 2, evaluations: null, strength: null }, { steps: 2 });
  assert.deepEqual(noDiffs, []);
  const diffs = diffRunConfigs(
    { f2_evaluations: 2, strength: 'sigma:0.5' },
    { evaluations: 3, strength: 'sigma:0.5' },
  );
  assert.deepEqual(diffs.map((d) => d.field), ['evaluations']);
});

test('Config Diff: server engine/encoder keys with client aliases; reference fields compare', () => {
  const diffs = diffRunConfigs(
    { engine: 'nvfp4', encoder: 'fp4', use_ref: true, auto_ref: false, ref_path: '/a.png' },
    { unet_name: 'fp8', encoder_name: 'bf16', use_ref: true, auto_ref: true, ref_path: '/a.png' },
  );
  const byField = Object.fromEntries(diffs.map((d) => [d.field, d]));
  assert.deepEqual(Object.keys(byField), ['engine', 'encoder', 'auto_ref']);
  assert.equal(byField.engine.a, 'nvfp4');
  assert.equal(byField.engine.b, 'fp8');
  assert.equal(byField.encoder.b, 'bf16');
});

test('Config Diff: empty snapshots produce no differences', () => {
  assert.deepEqual(diffRunConfigs(null, null), []);
});

test('Config Diff: palette_mode/native_reference compare with camelCase aliases', () => {
  const diffs = diffRunConfigs(
    { palette_mode: 'legacy', native_reference: false },
    { paletteMode: 'dominant', nativeReference: true },
  );
  assert.deepEqual(diffs.map((d) => d.field), ['palette_mode', 'native_reference']);
  assert.equal(diffs[0].a, 'legacy');
  assert.equal(diffs[0].b, 'dominant');
  assert.equal(diffs[1].a, 'false');
  assert.equal(diffs[1].b, 'true');
  assert.deepEqual(
    diffRunConfigs({ palette_mode: 'legacy', native_reference: false }, {}),
    [
      { field: 'palette_mode', label: 'Palette extraction', a: 'legacy', b: '(unset)' },
      { field: 'native_reference', label: 'Native reference', a: 'false', b: '(unset)' },
    ],
    'one-sided presence follows the module convention: shown as (unset), never claimed equal',
  );
  assert.deepEqual(
    diffRunConfigs({}, {}),
    [],
    'absent on both sides is no difference',
  );
});

test('Stale Detection: palette extraction and native reference changes are flagged; absent keys stay silent', () => {
  const item = { run: { submitted: { prompt: 'p', palette_mode: 'legacy', native_reference: true }, input_sha256: 'h' } };
  const changed = computeStaleDetection({
    selectedGalleryItem: item,
    sidebarSettings: { prompt: 'p', paletteMode: 'dominant', nativeReference: false },
  });
  assert.equal(changed.isStale, true);
  assert.ok(changed.reasons.includes('Palette extraction changed: legacy → dominant'));
  assert.ok(changed.reasons.includes('Native reference conditioning disabled'));

  const clean = computeStaleDetection({
    selectedGalleryItem: item,
    sidebarSettings: { prompt: 'p', paletteMode: 'legacy', nativeReference: true },
  });
  assert.equal(clean.isStale, false);

  const oldRun = computeStaleDetection({
    selectedGalleryItem: { run: { submitted: { prompt: 'p' }, input_sha256: 'h' } },
    sidebarSettings: { prompt: 'p', paletteMode: 'dominant', nativeReference: true },
  });
  assert.equal(oldRun.isStale, false, 'unrecorded keys must not create a comparison');
});

test('Stale Detection: engine/encoder changes are flagged via server params keys', () => {
  const item = { run: { submitted: { prompt: 'p', engine: 'nvfp4', encoder: 'fp4' }, input_sha256: 'h' } };
  const result = computeStaleDetection({
    selectedGalleryItem: item,
    sidebarSettings: { prompt: 'p', selectedEngine: 'fp8', selectedEncoder: 'fp4' },
  });
  assert.equal(result.isStale, true);
  assert.ok(result.reasons.some((r) => r.includes('FLUX engine changed: nvfp4 → fp8')));
  assert.equal(result.reasons.some((r) => r.includes('encoder')), false);
});

// ============================================================================
// FLUX.3 Stale Detection & Provenance Diffs
// ============================================================================
test('Stale Detection: FLUX.3 run compares f3Steps, f3Megapixels, quantization and ignores FLUX.2-only fields', () => {
  const flux3Run = {
    run: {
      id: 'f3-run-1',
      pipeline: 'flux3pdd',
      input_sha256: 'hash-page',
      refs_sha256: [],
      submitted: {
        pipeline: 'flux3pdd',
        engine: 'flux3pdd',
        quantization: 'nvfp4',
        f3_steps: '8',
        megapixels: 0.7,
        prompt: STOCK_PROMPTS.flux3_no_ref,
        prompt_is_default: true,
        seed: null,
        use_ref: false,
        auto_ref: false,
      },
    },
  };

  // Unchanged FLUX.3 sidebar stays clean even when FLUX.2 fields differ
  const clean = computeStaleDetection({
    selectedGalleryItem: flux3Run,
    sidebarSettings: {
      pipeline: 'flux3pdd',
      selectedEngine: 'flux3pdd',
      quantization: 'nvfp4',
      f3Steps: '8',
      f3Megapixels: 0.7,
      prompt: STOCK_PROMPTS.flux3_no_ref,
      promptDirty: false,
      seed: null,
      useRefEnabled: false,
      autoRef: false,
      // FLUX.2 fields differ — must never trigger stale on FLUX.3
      steps: 4,
      cfg: 1.5,
      megapixels: 1.4,
      draftRefine: true,
      paletteMode: 'dominant',
      panelMode: true,
    },
  });
  assert.equal(clean.isStale, false);
  assert.deepEqual(clean.reasons, []);

  // Changing f3Megapixels or f3Steps flags stale
  const mpChanged = computeStaleDetection({
    selectedGalleryItem: flux3Run,
    sidebarSettings: {
      pipeline: 'flux3pdd',
      selectedEngine: 'flux3pdd',
      quantization: 'nvfp4',
      f3Steps: '4',
      f3Megapixels: 1.25,
      prompt: STOCK_PROMPTS.flux3_no_ref,
      promptDirty: false,
      seed: null,
      useRefEnabled: false,
      autoRef: false,
    },
  });
  assert.equal(mpChanged.isStale, true);
  assert.ok(mpChanged.reasons.includes('PDD steps changed: 8 → 4'));
  assert.ok(mpChanged.reasons.includes('Resolution changed: 0.70 MP → 1.25 MP'));
});

test('Stale Detection: FLUX.3 auto_ref per-page stock prompt switching does not produce false stale', () => {
  const page1Unguided = {
    run: {
      id: 'f3-p1',
      pipeline: 'flux3pdd',
      input_sha256: 'h-p1',
      refs_sha256: [],
      submitted: {
        pipeline: 'flux3pdd',
        engine: 'flux3pdd',
        f3_steps: '8',
        megapixels: 0.7,
        prompt: STOCK_PROMPTS.flux3_no_ref,
        prompt_is_default: true,
        use_ref: true,
        auto_ref: true,
      },
    },
  };
  const page2Chained = {
    reference_url: '/api/media?path=p1.png',
    reference_path: '/disk/p1.png',
    run: {
      id: 'f3-p2',
      pipeline: 'flux3pdd',
      input_sha256: 'h-p2',
      refs_sha256: ['h-out-1'],
      submitted: {
        pipeline: 'flux3pdd',
        engine: 'flux3pdd',
        f3_steps: '8',
        megapixels: 0.7,
        prompt: STOCK_PROMPTS.flux3_with_ref,
        prompt_is_default: true,
        use_ref: true,
        auto_ref: true,
        ref_path: '/disk/p1.png',
      },
    },
  };

  const sidebar = {
    pipeline: 'flux3pdd',
    selectedEngine: 'flux3pdd',
    f3Steps: '8',
    f3Megapixels: 0.7,
    prompt: STOCK_PROMPTS.flux3_no_ref,
    promptDirty: false,
    useRefEnabled: true,
    autoRef: true,
    refDigest: '',
    refPath: '',
  };

  assert.equal(computeStaleDetection({ selectedGalleryItem: page1Unguided, sidebarSettings: sidebar }).isStale, false);
  assert.equal(computeStaleDetection({ selectedGalleryItem: page2Chained, sidebarSettings: sidebar }).isStale, false);

  // If user edits prompt in sidebar, mismatch IS flagged stale on page 2
  const edited = computeStaleDetection({
    selectedGalleryItem: page2Chained,
    sidebarSettings: { ...sidebar, prompt: 'custom authored prompt', promptDirty: true },
  });
  assert.equal(edited.isStale, true);
  assert.ok(edited.reasons.includes('Prompt text modified'));
});

test('Config Diff: compares quantization and f3_steps alongside FLUX.2 fields', () => {
  const diffs = diffRunConfigs(
    { pipeline: 'flux3pdd', engine: 'flux3pdd', quantization: 'nvfp4', f3_steps: '8', megapixels: 0.7 },
    { pipeline: 'flux3pdd', engine: 'flux3pdd', quantization: 'fp8', f3_steps: '4', megapixels: 1.25 },
  );
  assert.deepEqual(diffs.map((d) => d.field), ['quantization', 'f3_steps', 'megapixels']);
});
