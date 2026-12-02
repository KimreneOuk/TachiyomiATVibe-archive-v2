export async function reviewRequest(path, body) {
  const options = body instanceof FormData ? { method: 'POST', body } : body ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  } : undefined;
  const response = await fetch('/api/cast/review/' + path, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(typeof result.detail === 'string' ? result.detail : 'Cast Review request failed.');
  }
  return result;
}

export function analyzeCastPage(scope, image) {
  const data = new FormData();
  data.set('scope', scope);
  data.set('image', image, 'page.png');
  return reviewRequest('analyze', data);
}

/** Crop each box from the page server-side; resolves { blob, filename } of the zip. */
export async function extractCastBoxes(scope, image, boxes, name) {
  const data = new FormData();
  data.set('scope', scope);
  data.set('boxes', JSON.stringify(boxes));
  data.set('name', name || '');
  data.set('image', image, 'page.png');
  const response = await fetch('/api/cast/review/extract', { method: 'POST', body: data });
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not extract the boxes.');
  }
  const filename = /filename="([^"]+)"/.exec(response.headers.get('Content-Disposition') || '')?.[1] || 'page_boxes.zip';
  return { blob: await response.blob(), filename };
}
