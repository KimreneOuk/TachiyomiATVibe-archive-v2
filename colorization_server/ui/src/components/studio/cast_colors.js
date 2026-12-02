const characterColors = ['#0284c7', '#db2777', '#15803d', '#7c3aed', '#b45309', '#0f766e'];

export function castColorsByBox(detections) {
  const colorsByCharacter = new Map();
  return new Map(detections.map(({ id, group_id }) => {
    const character = group_id == null ? `box:${id}` : `group:${group_id}`;
    if (!colorsByCharacter.has(character)) {
      const index = colorsByCharacter.size;
      const hue = Math.round(index * 137.508) % 360;
      colorsByCharacter.set(character, characterColors[index] ?? `hsl(${hue} 75% 42%)`);
    }
    return [id, colorsByCharacter.get(character)];
  }));
}
