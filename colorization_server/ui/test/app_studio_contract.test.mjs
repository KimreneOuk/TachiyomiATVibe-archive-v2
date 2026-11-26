// App <-> studio component prop contract: every required prop a component
// destructures must be passed at each App.jsx call site, and every prop App
// passes must exist in the component signature. Guards against rename drift
// that silently breaks studio wiring (e.g. upload handlers, tab state).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const studioDir = fileURLToPath(new URL('../src/components/studio/', import.meta.url));
const appSrc = readFileSync(new URL('../src/App.jsx', import.meta.url), 'utf8');
const appLines = appSrc.split('\n');

function studioImportsRenderedByApp() {
  const entries = [];
  const re = /import\s+(\w+)\s+from\s+'\.\/components\/studio\/([A-Za-z]\w+)'/g;
  let m;
  while ((m = re.exec(appSrc)) !== null) entries.push(m[1]);
  return entries;
}

function signatureProps(src, componentName) {
  const marker = `export default function ${componentName}(`;
  const start = src.indexOf(marker);
  assert.ok(start !== -1, `${componentName}: expected single default export signature`);
  const openBrace = src.indexOf('{', start);
  let depth = 0;
  let end = -1;
  for (let i = openBrace; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') {
      depth--;
      if (depth === 0) { end = i; break; }
    }
  }
  const body = src.slice(openBrace + 1, end);
  const props = new Map();
  for (const rawLine of body.split('\n')) {
    const line = rawLine.replace(/\/\/.*$/, '').replace(/\/\*.*?\*\//g, '').trim();
    for (const part of line.split(',').map((p) => p.trim()).filter(Boolean)) {
      const m = part.match(/^([A-Za-z_$][\w$]*)(?::\s*[\w$]+)?(?:\s*=\s*.+)?$/);
      if (m) props.set(m[1], { required: !/=/.test(part) });
    }
  }
  return props;
}

function invocationProps(componentName) {
  const sites = [];
  const open = `<${componentName}`;
  for (let i = 0; i < appLines.length; i++) {
    if (!appLines[i].includes(open)) continue;
    const props = [];
    for (let j = i + 1; j < appLines.length; j++) {
      const trimmed = appLines[j].trim();
      const closesTag = trimmed.includes('/>') || trimmed === '>' || trimmed.startsWith(`</${componentName}`);
      const opensAnotherTag = /^<\/?[A-Z]/.test(trimmed);
      if (closesTag || opensAnotherTag) break;
      const m = trimmed.match(/^([A-Za-z_][\w$]*)=/);
      if (m) props.push(m[1]);
    }
    sites.push({ line: i + 1, props });
  }
  assert.ok(sites.length > 0, `${componentName}: expected at least one JSX call site in App.jsx`);
  return sites;
}

function isStudioComponent(name) {
  // Default imports from the studio dir may be components (.jsx, rendered by
  // App and prop-contracted) or plain modules like hooks (.js, never JSX).
  try {
    readFileSync(new URL(`../src/components/studio/${name}.jsx`, import.meta.url));
    return true;
  } catch {
    return false;
  }
}

test('studio components rendered by App exist on disk', () => {
  const names = studioImportsRenderedByApp();
  assert.ok(names.length > 0, 'App.jsx must import at least one studio component');
  const onDisk = new Set(readdirSync(studioDir).filter((f) => f.endsWith('.jsx') || f.endsWith('.js')).map((f) => f.replace(/\.(jsx|js)$/, '')));
  for (const name of names) {
    assert.ok(onDisk.has(name), `imported studio module missing on disk: ${name}`);
  }
});

for (const componentName of studioImportsRenderedByApp().filter(isStudioComponent)) {
  test(`${componentName}: App call sites satisfy the component prop contract`, () => {
    const src = readFileSync(new URL(`../src/components/studio/${componentName}.jsx`, import.meta.url), 'utf8');
    const signature = signatureProps(src, componentName);
    const sites = invocationProps(componentName);
    for (const site of sites) {
      const passed = new Set(site.props);
      const missing = [...signature.entries()]
        .filter(([name, meta]) => meta.required && !passed.has(name))
        .map(([name]) => name);
      assert.deepEqual(
        missing,
        [],
        `${componentName} (App.jsx:${site.line}) missing required props: ${missing.join(', ')}`
      );
      const unknown = site.props.filter((name) => !signature.has(name));
      assert.deepEqual(
        unknown,
        [],
        `${componentName} (App.jsx:${site.line}) passed props not in signature: ${unknown.join(', ')}`
      );
    }
  });
}

test('AssetDrawer owns its pages/reference tab state internally', () => {
  const src = readFileSync(new URL('../src/components/studio/AssetDrawer.jsx', import.meta.url), 'utf8');
  assert.match(src, /useState\('pages'\)/, 'drawer must default to the pages upload tab');
  const signature = signatureProps(src, 'AssetDrawer');
  assert.ok(!signature.has('activeTab') && !signature.has('setActiveTab'),
    'pages/reference tab is drawer-internal state and must not be an App-owned prop');
});
