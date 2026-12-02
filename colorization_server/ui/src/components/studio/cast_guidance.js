import { analyzeCastPage, reviewRequest } from './cast_review_api.js';
import { castColorsByBox } from './cast_colors.js';

export const castRoles = ['hair', 'skin', 'eyes', 'clothing'];
export const unmatchedGroup = { key: 'other', id: null, name: 'Other', color: '#64748b' };

export function groupBoxesByCharacter(boxes) {
  const colors = castColorsByBox(boxes);
  const groups = new Map();
  for (const box of boxes) {
    const key = box.character_id || unmatchedGroup.key;
    if (!groups.has(key)) groups.set(key, box.character_id
      ? { key, id: box.character_id, name: box.name || 'Unknown character', color: colors.get(box.id), boxes: [] }
      : { ...unmatchedGroup, boxes: [] });
    groups.get(key).boxes.push(box);
  }
  return [...groups.values()].sort((left, right) => Number(left.id === null) - Number(right.id === null));
}

function editsKey(scope, pageDigest) {
  return 'studio-cast-page:' + JSON.stringify([scope.trim(), pageDigest]);
}

function capturePageEdits(scope) {
  const pending = new Map();
  const prefix = editsKey(scope, '').slice(0, -2);
  try {
    for (const key of Object.keys(localStorage)) {
      if (key.startsWith(prefix)) {
        const digest = key.slice(prefix.length, -2);
        pending.set(digest, readCastEdits(scope, digest));
      }
    }
  } catch {
    return pending;
  }
  return pending;
}

export function readCastEdits(scope, pageDigest) {
  if (!pageDigest) return {};
  try {
    return JSON.parse(localStorage.getItem(editsKey(scope, pageDigest))) || {};
  } catch {
    return {};
  }
}

export function writeCastEdits(scope, pageDigest, edits) {
  localStorage.setItem(editsKey(scope, pageDigest), JSON.stringify(edits));
}

export const boxKey = (box) => box.manual ? box.id : box.bbox.join(',');

export function castDetections(analysis, edits) {
  return [...analysis.detections, ...Object.values(edits).filter((box) => box.manual)];
}

export function applyCastEdits(analysis, edits) {
  return castDetections(analysis, edits).map((box) => {
    const edit = edits[boxKey(box)];
    return edit ? { ...box, ...edit } : box;
  }).filter((box) => !box.excluded);
}

function placeForBox([x, y, w, h], width, height) {
  const thirds = (value) => Math.min(2, Math.max(0, Math.floor(value * 3)));
  return [
    ['top', 'middle', 'bottom'][thirds((y + h / 2) / height)],
    ['left', 'center', 'right'][thirds((x + w / 2) / width)],
  ].join(' ');
}

export function resolveCastGuidance(analysis, characters, edits) {
  const bank = new Map(characters.map((character) => [character.id, character]));
  const byLocation = new Map();
  for (const box of applyCastEdits(analysis, edits)) {
    const location = placeForBox(box.bbox, analysis.width, analysis.height);
    if (!byLocation.has(location)) byLocation.set(location, []);
    byLocation.get(location).push(box);
  }
  const boxes = [];
  const text = [...byLocation].flatMap(([location, members]) => {
    const ids = new Set(members.map((box) => box.character_id || null));
    if (ids.size !== 1) return [];
    const character = bank.get(ids.values().next().value);
    const colors = castRoles.flatMap((role) => {
      const swatch = character?.swatches?.find((value) => value.label === role);
      return swatch ? [`${swatch.description || swatch.hex} ${role}`] : [];
    });
    if (!colors.length) return [];
    boxes.push(...members.map((box) => ({ character_id: character.id, bbox: box.bbox })));
    return [`Give the character in the ${location} of the page ${colors.join(', ')}.`];
  }).join('\n');
  return { text, boxes };
}

export const buildCastGuidance = (analysis, characters, edits) => resolveCastGuidance(analysis, characters, edits).text;

export function charactersWithPaletteSet(characters, referenceSet) {
  return referenceSet ? characters.map((character) => ({
    ...character, swatches: referenceSet.palettes[character.id] || [],
  })) : characters;
}

export async function captureCastGuidance(scope, files, setId) {
  const edits = capturePageEdits(scope);
  const { characters, reference_sets: sets, revision } = await reviewRequest('bank?' + new URLSearchParams({ scope }));
  if (setId && !sets[setId]) throw new Error('The selected reference set is unavailable. Choose another set in Reference Guidance.');
  const cast = charactersWithPaletteSet(characters, sets[setId]);
  const guidance = {};
  for (const file of files) {
    const analysis = await analyzeCastPage(scope, file.blob);
    if (analysis.bank_revision !== revision) throw new Error('The cast bank changed during capture. Queue the pages again to use the new settings.');
    guidance[analysis.page_digest] = { ...resolveCastGuidance(analysis, cast, edits.get(analysis.page_digest) || {}),
      bank_revision: revision, set_id: setId || '' };
  }
  return guidance;
}
