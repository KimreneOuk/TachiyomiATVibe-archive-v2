import { useEffect, useRef, useState } from 'react';
import { analyzeCastPage, extractCastBoxes, reviewRequest } from './cast_review_api';
import { applyCastEdits, boxKey, buildCastGuidance, castDetections, castRoles, charactersWithPaletteSet, groupBoxesByCharacter, readCastEdits, writeCastEdits } from './cast_guidance';
import { castColorsByBox } from './cast_colors';
import CastConnections from './CastConnections';

const field = 'w-full min-w-0 rounded-lg border border-[var(--border)] bg-[var(--bg-input)] p-2';
const action = 'rounded-lg border border-[var(--border)] bg-[var(--bg-input)] px-3 py-2 disabled:opacity-50';
const tile = 'overflow-hidden rounded-lg border border-[var(--border)] bg-[var(--bg-card)]';
const emptyPalette = [];
const titles = { overview: 'Reference guidance', image: 'Image reference', page: 'Review page matches' };

export default function CastReview({
  pageUrl, resolvePageBlob, bankScope, isGenerating, automaticAnalysis, onReferencesSaved,
  refFile, refPath, refPreviewUrl, onRefChange, onClearRef, castPrompt, onCastPromptChange, isFlux3,
  referenceSetId, onReferenceSetChange,
  openRequested, onOpened, useRefEnabled, setUseRefEnabled, autoRef, setAutoRef, nativeReference, setNativeReference,
  onNavigateToPages,
}) {
  const dialog = useRef(null);
  const title = useRef(null);
  const [view, setView] = useState('overview');
  const [bank, setBank] = useState([]);
  const [referenceSets, setReferenceSets] = useState({});
  const [setDeleting, setSetDeleting] = useState(false);
  const [editingId, setEditingId] = useState('');
  const [unavailable, setUnavailable] = useState('');
  const [error, setError] = useState('');
  const [pending, setPending] = useState('');
  const [manualAnalysis, setManualAnalysis] = useState(null);
  const [activeId, setActiveId] = useState(null);
  const [editState, setEditState] = useState(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [zoom, setZoom] = useState(false);
  const [deletingId, setDeletingId] = useState('');
  const [extracted, setExtracted] = useState(null);
  const analysis = manualAnalysis || automaticAnalysis;
  const digest = analysis?.page_digest;
  const edits = editState?.digest === digest ? editState?.edits ?? {} : readCastEdits(bankScope, digest);
  const detections = analysis ? castDetections(analysis, edits) : [];
  const names = new Map(bank.map(({ id, name }) => [id, name]));
  // A box linked to a profile that no longer exists counts as unassigned.
  const withName = (box) => {
    const merged = { ...box, ...edits[boxKey(box)] };
    const id = bank.some((entry) => entry.id === merged.character_id) ? merged.character_id : null;
    return { ...merged, character_id: id, name: names.get(id) || null, group_id: id ? 'cast:' + id : merged.group_id };
  };
  const pageBoxes = analysis ? applyCastEdits(analysis, edits).map(withName) : [];
  const colors = castColorsByBox(pageBoxes);
  const groups = groupBoxesByCharacter(pageBoxes);
  const namedCount = pageBoxes.filter((box) => box.name).length;
  const active = detections.find((box) => box.id === activeId);
  const activeEdit = active ? edits[boxKey(active)] : null;
  const referenceSet = referenceSets[referenceSetId];
  const cast = charactersWithPaletteSet(bank, referenceSet);
  const profile = cast.find((entry) => entry.id === editingId);
  const referenceUrl = refPreviewUrl || (refPath ? '/api/media?' + new URLSearchParams({ path: refPath }) : null);
  const swatches = referenceUrl && extracted?.source === referenceUrl ? extracted.colors : emptyPalette;
  const activeCharacter = active ? (activeEdit && Object.hasOwn(activeEdit, 'character_id') ? activeEdit.character_id : active.character_id) : '';
  const prompt = analysis && buildCastGuidance(analysis, cast, edits);
  const matchStatus = !pageUrl ? 'No page selected' : !analysis ? 'Page selected'
    : pageBoxes.length ? `${namedCount} of ${pageBoxes.length} boxes named${castPrompt && prompt ? ' · guidance ready' : ''}`
      : 'No character boxes on this page';

  async function run(label, task) {
    setPending(label);
    setError('');
    try {
      await task();
    } catch (err) {
      setError(err.message);
    } finally {
      setPending('');
    }
  }

  async function loadBank() {
    const data = await reviewRequest('bank?' + new URLSearchParams({ scope: bankScope }));
    setBank(data.characters);
    setReferenceSets(data.reference_sets);
    setUnavailable(data.unavailable_reason);
    setEditingId((id) => data.characters.some((entry) => entry.id === id) ? id : data.characters[0]?.id || '');
  }

  function open() {
    const parent = dialog.current.closest('details');
    if (parent) parent.open = true;
    setView('overview');
    dialog.current.showModal();
    title.current.focus();
    run('Loading cast profiles', loadBank);
  }

  function reviewPage() {
    if (pageUrl) setView('page');
    else {
      dialog.current.close();
      onNavigateToPages?.();
    }
  }

  useEffect(() => {
    if (openRequested && !isGenerating && bankScope.trim()) {
      open();
      onOpened?.();
    }
  }, [openRequested, isGenerating, bankScope]);

  useEffect(() => {
    if (dialog.current.open) title.current.focus();
  }, [view]);

  function updateProfile(changes, id = editingId) {
    run('Saving cast profile', async () => {
      const result = await reviewRequest('profile', { ...changes, id, scope: bankScope });
      await loadBank();
      if (!changes.delete) setEditingId(result.edited_id);
      if (changes.delete || changes.remove_crop) {
        setManualAnalysis(null);
        onReferencesSaved?.();
      }
      setDeletingId('');
    });
  }

  function updateReferenceSet(changes) {
    run('Saving reference set', async () => {
      const result = await reviewRequest('reference-set', { ...changes, scope: bankScope });
      await loadBank();
      onReferenceSetChange(changes.delete ? '' : result.id);
      setSetDeleting(false);
    });
  }

  function uploadCrops(files, replaceCrop = '') {
    if (!files?.length || !profile) return;
    const data = new FormData();
    data.set('scope', bankScope);
    data.set('name', profile.name);
    data.set('character_id', profile.id);
    if (replaceCrop) data.set('replace_crop', replaceCrop);
    for (const file of files) data.append('files', file);
    run('Embedding reference crops', async () => {
      await reviewRequest('references', data);
      await loadBank();
      setManualAnalysis(null);
      onReferencesSaved?.();
    });
  }

  function extractPalette() {
    const data = new FormData();
    if (refFile) data.set('file', refFile);
    else data.set('image_path', refPath);
    run('Extracting palette', async () => {
      const response = await fetch('/api/extract-palette', { method: 'POST', body: data });
      if (!response.ok) throw new Error('Could not extract swatches from the reference image.');
      const result = await response.json();
      setExtracted({ source: referenceUrl, colors: [...new Set(result.colors)], digest: result.source_digest });
    });
  }

  function analyze() {
    run('Detecting and matching characters', async () => {
      const image = await resolvePageBlob();
      if (!image) throw new Error('Select a page to analyze.');
      setManualAnalysis(await analyzeCastPage(bankScope, image));
      setActiveId(null);
    });
  }

  function extract() {
    run('Extracting boxes', async () => {
      const image = await resolvePageBlob();
      if (!image) throw new Error('Select a page to extract.');
      const boxes = pageBoxes.map(({ bbox, character_id }) => ({ bbox, character_id: character_id || null }));
      const { blob, filename } = await extractCastBoxes(bankScope, image, boxes, image.name);
      const url = URL.createObjectURL(blob);
      const link = Object.assign(document.createElement('a'), { href: url, download: filename });
      dialog.current.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }

  function selectBox(box) {
    setActiveId(box.id);
    const edited = edits[boxKey(box)];
    const id = edited && Object.hasOwn(edited, 'character_id') ? edited.character_id : box.character_id;
    if (bank.some((entry) => entry.id === id)) setEditingId(id);
  }

  function saveEdits(next) {
    try {
      writeCastEdits(bankScope, digest, next);
      setEditState({ digest, edits: next });
      setError('');
      return true;
    } catch {
      setError('Studio could not save the page edit in this browser.');
      return false;
    }
  }

  function saveBox(changes) {
    if (!active || !digest) return;
    const key = boxKey(active);
    const next = { ...edits };
    if (changes) next[key] = { ...next[key], ...changes };
    else delete next[key];
    if (saveEdits(next) && !changes && active.manual) setActiveId(null);
  }

  function addBox() {
    const numbers = detections.filter((box) => box.manual).map((box) => Number(box.id.slice(2)));
    const id = 'M-' + (Math.max(0, ...numbers) + 1);
    const bbox = [Math.floor(analysis.width / 3), Math.floor(analysis.height / 3),
      Math.max(1, Math.floor(analysis.width / 3)), Math.max(1, Math.floor(analysis.height / 3))];
    if (saveEdits({ ...edits, [id]: { id, bbox, manual: true, character_id: null } })) setActiveId(id);
  }

  function saveBoxGeometry(event) {
    event.preventDefault();
    const [x, y, w, h] = Array.from(new FormData(event.currentTarget).values(), Number);
    if (x + w > analysis.width || y + h > analysis.height) {
      setError('The box must fit inside the page.');
      return;
    }
    saveBox({ bbox: [x, y, w, h] });
  }

  const pickImage = (
    <label className={action + ' cursor-pointer'}>{referenceUrl ? 'Replace image' : 'Choose image'}
      <input type="file" accept="image/*" className="sr-only" onChange={(event) => {
        if (event.target.files[0]) onRefChange(event.target.files[0], view === 'image');
        event.target.value = '';
      }} />
    </label>
  );

  return (
    <>
      <button type="button" className={action + ' w-full text-left font-semibold'} onClick={open} disabled={!bankScope?.trim() || isGenerating}>
        Configure references
      </button>
      <dialog ref={dialog} aria-labelledby="cast-review-title"
        className={"m-auto max-h-[94vh] max-w-none overflow-auto rounded-2xl border border-[var(--border)] bg-[var(--bg-panel)] p-4 text-[var(--text-main)] backdrop:bg-black/65 " + (view === 'page' ? 'w-[min(94rem,98vw)]' : view === 'palette' ? 'w-[min(64rem,96vw)]' : 'w-[min(46rem,96vw)]')}>
        <header className="mb-3 flex flex-wrap items-center gap-3">
          {view !== 'overview' && <button type="button" className={action} onClick={() => setView('overview')}>Overview</button>}
          <h2 ref={title} tabIndex={-1} id="cast-review-title" className="mr-auto text-lg font-bold">
            {view === 'palette' ? (castPrompt ? 'Set up cast colors' : 'Cast profiles') : titles[view]}
          </h2>
          {view === 'page' && <button type="button" className={action} onClick={analyze} disabled={!pageUrl || !resolvePageBlob || !!pending || !!unavailable}>Analyze selected page</button>}
          <button type="button" className={action} onClick={() => dialog.current.close()}>Close</button>
        </header>
        {pending && <p role="status" className="mb-2">{pending}&hellip;</p>}
        {(error || (view === 'page' && unavailable)) && <p role="alert" className="mb-2 text-amber-500">{error || unavailable}</p>}

        {view === 'overview' && <div className="space-y-4">
          <fieldset className={field + ' space-y-2'}>
            <legend className="font-semibold">How should FLUX get color guidance?</legend>
            <label className="flex items-start gap-3 p-2">
              <input type="radio" name="reference-mode" checked={!castPrompt} onChange={() => onCastPromptChange(false)} />
              <span><strong>Image reference</strong><br />{isFlux3 ? 'One color image, such as a cover, guides the whole run. FLUX sees it with each page.' : 'Use the image as a color palette, with optional direct FLUX.2 conditioning.'}</span>
            </label>
            <label className="flex items-start gap-3 p-2">
              <input type="radio" name="reference-mode" disabled={!isFlux3} checked={castPrompt} onChange={() => onCastPromptChange(true)} />
              <span><strong>Cast colors in prompt</strong><br />{isFlux3 ? 'Each named character gets their own colors, described in words. FLUX never sees a color image.' : 'Available for full-page FLUX.3 runs.'}</span>
            </label>
          </fieldset>
          <div className="grid gap-3 sm:grid-cols-2">
            <section className={field + ' space-y-2'}>
              <h3 className="font-semibold">{castPrompt ? 'Cast palettes' : 'Image reference'}</h3>
              {castPrompt ? <>
                <p>{referenceSet?.name || 'Default cast palettes'} · {cast.filter((entry) => entry.swatches.length).length} characters with colors</p>
                <button type="button" className={action} onClick={() => setView('palette')}>Set up cast colors</button>
              </> : <>
                <div className="flex items-start gap-3">
                  {referenceUrl && <img src={referenceUrl} alt="Selected color source" className="h-16 w-16 shrink-0 rounded-md object-contain" />}
                  <div className="min-w-0 space-y-1">
                    <p className="break-all">{refFile?.name || refPath?.split(/[\\/]/).pop() || 'No image selected'}</p>
                    <p>{useRefEnabled ? autoRef ? 'Auto-chain on' : referenceUrl ? 'Enabled' : 'Waiting for a reference image' : 'Off'}</p>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button type="button" className={action} onClick={() => setView('image')}>{referenceUrl ? 'Image reference settings' : 'Choose a reference image'}</button>
                  <button type="button" className={action} onClick={() => setView('palette')}>Cast profiles</button>
                </div>
              </>}
            </section>
            <section className={field + ' space-y-2'}>
              <h3 className="font-semibold">Page matches</h3>
              <p>{matchStatus}</p>
              <button type="button" className={action} onClick={reviewPage}>{pageUrl ? 'Review page matches' : 'Select a page in Studio'}</button>
            </section>
          </div>
          <p className="text-xs text-[var(--text-soft)]">There is only one reference setup. The Assets tab and this Configuration panel are shortcuts to this window.</p>
        </div>}

        {view === 'image' && <div className="space-y-4">
          <section className="space-y-3" aria-label="Image reference settings">
            <div className={field + ' space-y-2'}>
              <label className="flex items-center gap-2"><input type="checkbox" checked={useRefEnabled} onChange={(event) => setUseRefEnabled(event.target.checked)} /> Enable image reference</label>
              <details>
                <summary className="cursor-pointer">Advanced reference options</summary>
                <div className="mt-2 space-y-2">
                  <label className="flex items-center gap-2"><input type="checkbox" checked={autoRef} onChange={(event) => setAutoRef(event.target.checked)} /> Use the previous output as the next page’s reference</label>
                  {!isFlux3 && <label className="flex items-center gap-2"><input type="checkbox" checked={nativeReference} onChange={(event) => setNativeReference(event.target.checked)} /> Send the color image directly to FLUX.2</label>}
                </div>
              </details>
            </div>
            <h3 className="font-semibold">Reference image</h3>
            {referenceUrl && <a href={referenceUrl} target="_blank" rel="noreferrer"><img src={referenceUrl} alt="Color reference" className="max-h-56 w-full rounded-lg object-contain" /></a>}
            <div className="flex flex-wrap gap-2 text-sm">
              {pickImage}
              {referenceUrl && <button type="button" className={action} onClick={onClearRef}>Remove image</button>}
            </div>
          </section>
          <footer className="border-t border-[var(--border)] pt-3">
            <button type="button" className={action} onClick={() => dialog.current.close()}>Done</button>
          </footer>
        </div>}

        {view === 'palette' && <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)] md:items-start">
          <section className="min-h-0 space-y-3 overflow-y-auto pr-1 md:max-h-[calc(94vh-9rem)]" aria-label="Palette source and profiles">
            {castPrompt && <details className={field}>
              <summary className="cursor-pointer font-semibold">Manage palette sets</summary>
              <div className="mt-2 space-y-2">
                <label className="block text-sm">Palette set
                  <select className={field} value={referenceSet ? referenceSetId : ''} disabled={!!pending} onChange={(event) => {
                    onReferenceSetChange(event.target.value);
                    setSetDeleting(false);
                  }}>
                    <option value="">Default cast palettes</option>
                    {Object.entries(referenceSets).map(([id, set]) => <option key={id} value={id}>{set.name}</option>)}
                  </select>
                </label>
                {referenceSetId && !referenceSet && !pending && <p className="text-xs text-amber-500">The saved set is unavailable in this session.</p>}
                <form key={JSON.stringify([referenceSetId, referenceSet?.name])} className="space-y-1" onSubmit={(event) => {
                  event.preventDefault();
                  const name = new FormData(event.currentTarget).get('name');
                  updateReferenceSet({ id: event.nativeEvent.submitter?.value || '', name, source_id: referenceSetId });
                }}>
                  <label className="block text-sm">Set name<input className={field} name="name" maxLength={100} defaultValue={referenceSet?.name || ''} required /></label>
                  <div className="flex flex-wrap gap-1 text-xs">
                    <button className={action} value="" disabled={!!pending}>Save as new set</button>
                    {referenceSet && <button className={action} value={referenceSetId} disabled={!!pending}>Rename set</button>}
                    {referenceSet && <button type="button" className={action} disabled={!!pending} onClick={() => setSetDeleting(true)}>Delete set…</button>}
                  </div>
                </form>
                {setDeleting && <div className={field + ' space-y-1'}>
                  <p className="text-sm">Delete {referenceSet?.name}? Cast profiles and their default palettes are kept.</p>
                  <button type="button" className={action} onClick={() => updateReferenceSet({ id: referenceSetId, delete: true })} disabled={!!pending}>Delete set</button>{' '}
                  <button type="button" className={action} onClick={() => setSetDeleting(false)}>Cancel</button>
                </div>}
              </div>
            </details>}
            {castPrompt && <>
              <h3 className="font-semibold">Color source for swatches</h3>
              {referenceUrl && <a href={referenceUrl} target="_blank" rel="noreferrer"><img src={referenceUrl} alt="Color reference" className="max-h-40 w-full rounded-lg object-contain" /></a>}
              <div className="flex flex-wrap gap-2 text-sm">
                {pickImage}
                {referenceUrl && <button type="button" className={action} onClick={onClearRef}>Remove image</button>}
                {referenceUrl && <button type="button" className={action} disabled={!!pending} onClick={extractPalette}>Extract swatches</button>}
              </div>
              {swatches.length > 0 && <div className="flex flex-wrap gap-1" aria-label="Extracted swatches">
                {swatches.map((hex) => <span key={hex} className="rounded border px-1 font-mono text-xs" style={{ backgroundColor: hex, color: '#fff', textShadow: '0 1px 4px #000, 0 0 2px #000' }}>{hex}</span>)}
              </div>}
            </>}
            <h3 className={castPrompt ? 'font-semibold pt-1 border-t border-[var(--border)]' : 'font-semibold'}>Cast profiles</h3>
            {bank.length > 0 && <label className="block text-sm">Edit profile
              <select className={field} value={editingId} onChange={(event) => setEditingId(event.target.value)}>
                {bank.map(({ id, name, references }) => <option key={id} value={id}>{name} · {references} crops</option>)}
              </select>
            </label>}
            <form className="space-y-1" onSubmit={(event) => {
              event.preventDefault();
              const form = event.currentTarget;
              updateProfile({ name: new FormData(form).get('name') }, '');
              form.reset();
            }}>
              <label className="block text-sm">New profile name<input className={field} name="name" maxLength={100} required /></label>
              <button className={action} disabled={!!pending}>Add profile</button>
            </form>
          </section>
          <section className="min-h-0 space-y-3 overflow-y-auto pr-1 md:max-h-[calc(94vh-9rem)]" aria-label="Cast editor">
            <h3 className="font-semibold">{castPrompt ? 'Edit character and colors' : 'Edit character'}</h3>
            {!profile && <p>Add a cast profile to save recognition crops{castPrompt ? ' and assign colors' : ''}.</p>}
            {profile && <div key={profile.id} className="space-y-3">
              <form key={profile.name} className="flex flex-wrap items-end gap-2" onSubmit={(event) => {
                event.preventDefault();
                updateProfile({ name: new FormData(event.currentTarget).get('name') });
              }}>
                <label className="min-w-0 flex-1 text-sm">Character name<input className={field} name="name" defaultValue={profile.name} maxLength={100} required /></label>
                <button className={action} disabled={!!pending}>Save name</button>
              </form>
              <h4 className="font-medium">Reference crops <span className="font-normal text-[var(--text-soft)]">· crops help MAGIv2 recognize this character</span></h4>
              <CropGrid profile={profile} bankScope={bankScope} pending={pending} unavailable={unavailable}
                onUpload={uploadCrops} onRemove={(cropId) => updateProfile({ remove_crop: cropId })} />
              {castPrompt && <CastPaletteForm key={JSON.stringify([referenceSetId, profile.swatches])} profile={profile} swatches={swatches}
                pending={pending} save={(values) => updateProfile({ swatches: values, set_id: referenceSetId,
                  source_digest: swatches.length ? extracted?.digest : undefined })} />}
              {deletingId === profile.id ? <div className={field + ' space-y-1'}>
                <p className="text-sm">Delete {profile.name}? Its page links will become unlinked.</p>
                <button type="button" className={action} disabled={!!pending} onClick={() => updateProfile({ delete: true })}>Delete profile</button>{' '}
                <button type="button" className={action} onClick={() => setDeletingId('')}>Cancel</button>
              </div> : <button type="button" className={action + ' text-rose-500'} onClick={() => setDeletingId(profile.id)}>Delete profile…</button>}
            </div>}
          </section>
        </div>}

        {view === 'palette' && <footer className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border)] pt-3">
          <p className="text-sm">{castPrompt
            ? (pageUrl ? 'Check where these colors will be applied.' : 'Select a page before reviewing character matches.')
            : (pageUrl ? 'Check which character each box belongs to.' : 'Select a page to name the character boxes.')}</p>
          <button type="button" className={action} onClick={reviewPage}>{pageUrl ? 'Next: Review page matches' : 'Select a page in Studio'}</button>
        </footer>}

        {view === 'page' && <div className="grid gap-4 md:grid-cols-[minmax(0,2.6fr)_minmax(14rem,1fr)]">
          <section className="min-w-0 space-y-2" aria-label="Page review">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="mr-auto font-semibold">Review page</h3>
              <button type="button" className={action} onClick={() => setZoom(!zoom)}>{zoom ? 'Fit page' : 'Actual size'}</button>
              <button type="button" className={action} onClick={() => setShowBoxes(!showBoxes)}>{showBoxes ? 'Hide boxes' : 'Show boxes'}</button>
              <button type="button" className={action} disabled={!digest} onClick={addBox}>Add box</button>
              <button type="button" className={action} disabled={!digest || !!pending} onClick={extract}>Extract boxes</button>
            </div>
            {pageUrl ? <div className="max-h-[68vh] overflow-auto rounded-xl bg-black/80 p-2">
              <div className="relative mx-auto w-fit">
                <img src={pageUrl} alt="Selected manga page" className={zoom ? 'block max-w-none' : 'block max-h-[64vh] max-w-full object-contain'} />
                {analysis && showBoxes && <CastConnections analysis={{ ...analysis, detections: pageBoxes }} showBoxes={false} />}
                {analysis && showBoxes && pageBoxes.map((box) => {
                  const [x, y, w, h] = box.bbox;
                  const original = detections.find((item) => item.id === box.id);
                  const label = box.name ? `${box.id} ${box.name}` : String(box.id);
                  return <button type="button" key={box.id} aria-label={`Select box ${box.id}${box.name ? ' · ' + box.name : ''}`} aria-pressed={activeId === box.id}
                    onClick={() => selectBox(original)}
                    className={'absolute border-2 ' + (activeId === box.id ? 'z-30 ring-2 ring-white' : 'z-20')}
                    style={{ left: x / analysis.width * 100 + '%', top: y / analysis.height * 100 + '%',
                      width: w / analysis.width * 100 + '%', height: h / analysis.height * 100 + '%', borderColor: colors.get(box.id) }}>
                    <span className="absolute left-0 top-0 max-w-full truncate bg-slate-900 px-1 text-xs text-white">{label}</span>
                  </button>;
                })}
              </div>
            </div> : <p>Select a page in Studio.</p>}
            {groups.length > 0 && <ul className="flex flex-wrap gap-1.5" aria-label="Characters on this page">
              {groups.map((group) => <li key={group.key} className="flex items-center gap-1.5 rounded-full border bg-[var(--bg-card)] px-2 py-0.5 text-xs"
                style={{ borderColor: group.color }}>
                <span aria-hidden="true" className="h-2 w-2 rounded-full" style={{ backgroundColor: group.color }} />
                <span className="font-semibold">{group.name}</span>
                <span className="text-[var(--text-dim)]">{group.boxes.length}</span>
              </li>)}
            </ul>}
            {analysis && <label className="block text-sm">Select detection
              <select className={field} value={activeId ?? ''} onChange={(event) => {
                const box = detections.find((item) => String(item.id) === event.target.value);
                if (box) selectBox(box);
              }}>
                <option value="" disabled>Choose a box</option>
                {detections.map((box) => {
                  const named = withName(box);
                  return <option key={box.id} value={box.id}>{named.name ? `Box ${box.id} · ${named.name}` : `Box ${box.id}`}{edits[boxKey(box)]?.excluded ? ' · Excluded' : ''}</option>;
                })}
              </select>
            </label>}
            {castPrompt && <details open className={field}>
              <summary className="cursor-pointer font-semibold">Cast prompt preview</summary>
              <p className="mt-1 whitespace-pre-line text-sm">{prompt || 'No unambiguous cast color guidance for this page.'}</p>
            </details>}
          </section>
          <section className="space-y-3" aria-label="Page match editor">
            <h3 className="font-semibold">Match a character</h3>
            {!active && <p>Select a box on the page to assign, rewire, or exclude it.</p>}
            {active && <div className={field + ' space-y-2'}>
              <label className="block text-sm">Link Box {active.id} to
                <select className={field} value={bank.some((entry) => entry.id === activeCharacter) ? activeCharacter : ''} onChange={(event) => {
                  const id = event.target.value;
                  saveBox({ character_id: id || null });
                  if (id) setEditingId(id);
                }}>
                  <option value="">Unlinked</option>
                  {bank.map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
                </select>
              </label>
              <p className="text-xs">{activeEdit && Object.hasOwn(activeEdit, 'character_id') ? 'Manually assigned'
                : activeCharacter ? 'Confident MAGIv2 match' : 'No confident match'}</p>
              <div className="flex flex-wrap gap-1 text-xs">
                <button type="button" className={action} onClick={() => saveBox({ character_id: null })}>Unlink box</button>
                <button type="button" className={action} onClick={() => saveBox({ excluded: !activeEdit?.excluded })}>{activeEdit?.excluded ? 'Restore box' : 'Exclude box'}</button>
                {activeEdit && <button type="button" className={action} onClick={() => saveBox(null)}>{active.manual ? 'Delete box' : 'Reset detection'}</button>}
              </div>
              <details>
                <summary className="cursor-pointer text-sm">Edit box bounds</summary>
                <form key={(activeEdit?.bbox || active.bbox).join(',')} onSubmit={saveBoxGeometry} className="mt-2 grid grid-cols-2 gap-2">
                  {['Left', 'Top', 'Width', 'Height'].map((label, index) => (
                    <label key={label} className="text-xs">{label}
                      <input name={label} type="number" min={index > 1 ? 1 : 0} required className={field} defaultValue={(activeEdit?.bbox || active.bbox)[index]} />
                    </label>
                  ))}
                  <button className={action + ' col-span-2'}>Save bounds</button>
                </form>
              </details>
            </div>}
            {activeCharacter && profile && <button type="button" className={action} onClick={() => setView('palette')}>{castPrompt ? 'Edit character colors' : 'Edit character'}</button>}
            <button type="button" className={action} onClick={() => dialog.current.close()}>Back to Studio</button>
          </section>
        </div>}
      </dialog>
    </>
  );
}

function CropGrid({ profile, bankScope, pending, unavailable, onUpload, onRemove }) {
  const locked = !!pending || !!unavailable;
  return (
    <div className="grid grid-cols-4 gap-2" aria-label="Reference crops">
      {profile.crops.map((crop) => {
        const url = '/api/cast/review/crop?' + new URLSearchParams({ scope: bankScope, character_id: profile.id, crop_id: crop.id });
        return (
          <div key={crop.id} className={tile}>
            {crop.available
              ? <a href={url} target="_blank" rel="noreferrer" className="block aspect-square bg-black/5"><img src={url} alt={profile.name + ' reference crop'} loading="lazy" className="h-full w-full object-contain" /></a>
              : <p className="flex aspect-square items-center justify-center p-1 text-center text-[10px] leading-tight text-[var(--text-soft)]">Image unavailable</p>}
            <div className="grid grid-cols-2 divide-x divide-[var(--border)] border-t border-[var(--border)] text-center text-[10px]">
              <label className="cursor-pointer py-1 hover:bg-black/5">Replace
                <input type="file" accept="image/*" className="sr-only" disabled={locked}
                  onChange={(event) => { onUpload(event.target.files, crop.id); event.target.value = ''; }} />
              </label>
              <button type="button" className="py-1 hover:bg-black/5" disabled={!!pending} onClick={() => onRemove(crop.id)}>Remove</button>
            </div>
          </div>
        );
      })}
      <label className={tile + ' flex aspect-square cursor-pointer flex-col items-center justify-center gap-0.5 border-dashed text-[var(--text-soft)] hover:border-[var(--accent)] hover:text-[var(--accent)]'}>
        <span className="text-lg leading-none">+</span>Add crops
        <input type="file" accept="image/*" multiple className="sr-only" disabled={locked}
          onChange={(event) => { onUpload(event.target.files); event.target.value = ''; }} />
      </label>
    </div>
  );
}

function CastPaletteForm({ profile, swatches, pending, save }) {
  const [palette, setPalette] = useState(() => Object.fromEntries(castRoles.map((role) => [
    role, profile.swatches.find((swatch) => swatch.label === role) || null,
  ])));
  function change(role, changes) {
    setPalette((previous) => ({ ...previous, [role]: changes ? { ...previous[role], ...changes } : null }));
  }
  return <form className="space-y-2" onSubmit={(event) => { event.preventDefault(); save(palette); }}>
    <h4 className="font-medium">Palette</h4>
    {castRoles.map((role) => <div key={role} className={field + ' space-y-1'}>
      <label className="flex items-center gap-2 capitalize">{role}
        <input type="color" value={palette[role]?.hex || '#000000'} onChange={(event) => change(role, { hex: event.target.value })} />
      </label>
      {swatches.length > 0 && <select aria-label={`Extracted ${role} swatch`} className={field} value="" onChange={(event) => change(role, { hex: event.target.value })}>
        <option value="" disabled>Choose extracted swatch</option>
        {swatches.map((hex) => <option key={hex} value={hex}>{hex}</option>)}
      </select>}
      {palette[role] && <div className="flex gap-1">
        <input className={field} aria-label={`${role} color description`} placeholder="Color name (optional)" maxLength={50}
          value={palette[role].description || ''} onChange={(event) => change(role, { description: event.target.value })} />
        <button type="button" className={action} onClick={() => change(role, null)}>Clear</button>
      </div>}
    </div>)}
    <button className={action} disabled={!!pending}>Save palette</button>
  </form>;
}
