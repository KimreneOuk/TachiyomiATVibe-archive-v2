/**
 * Computes lowercase hex SHA-256 for a Blob, File, or ArrayBuffer.
 * Uses Web Crypto API (supported in all modern browsers and Node 16+).
 */
export async function computeSha256Hex(blobOrBuffer) {
  if (!blobOrBuffer) return '';
  let buffer;
  if (blobOrBuffer instanceof ArrayBuffer) {
    buffer = blobOrBuffer;
  } else if (ArrayBuffer.isView(blobOrBuffer)) {
    buffer = blobOrBuffer.buffer.slice(blobOrBuffer.byteOffset, blobOrBuffer.byteOffset + blobOrBuffer.byteLength);
  } else if (typeof blobOrBuffer.arrayBuffer === 'function') {
    buffer = await blobOrBuffer.arrayBuffer();
  } else {
    throw new TypeError('Expected Blob, File, ArrayBuffer or ArrayBufferView');
  }

  const hashBuffer = await crypto.subtle.digest('SHA-256', buffer);
  const hashArray = Array.from(new Uint8Array(hashBuffer));
  return hashArray.map((b) => b.toString(16).padStart(2, '0')).join('');
}
