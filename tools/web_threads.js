// The threads of a page built by tools/web.py. This one file runs in three places:
//
// - on the page (`run`): hands the canvas to the program's own worker, passes on what the player
//   does, keeps files, and starts a worker for every thread the program asks for (a worker that
//   waits for another cannot start one itself, and the page never waits);
// - in the program's worker: `main` runs there, so it may wait for its threads like a native
//   program. It has no page, so `stage` puts up what the program (winit, above all) asks a page for;
// - in each thread's worker: one piece of the program's work after another
//   (engine/src/platform/workers.rs).

const STACK = 2 * 1024 * 1024; // A native thread's.

// ---------------------------------------------------------------- the page

const POINTER = ['pointermove', 'pointerdown', 'pointerup', 'pointercancel', 'pointerover', 'pointerout'];
const POINTER_PARTS = ['pointerId', 'pointerType', 'isPrimary', 'pressure', 'button', 'buttons', 'offsetX', 'offsetY',
  'clientX', 'clientY', 'movementX', 'movementY', 'shiftKey', 'ctrlKey', 'altKey', 'metaKey'];
const WHEEL_PARTS = [...POINTER_PARTS.slice(4), 'deltaX', 'deltaY', 'deltaZ', 'deltaMode'];
const KEY_PARTS = ['key', 'code', 'location', 'repeat', 'isComposing', 'shiftKey', 'ctrlKey', 'altKey', 'metaKey'];
const take = (event, parts) => Object.fromEntries(parts.map(p => [p, event[p]]));

/** Shared memory is only for a page whose server sends two headers. Where it doesn't, a service
 * worker of the page's own (engine_headers.js) adds them, from the second load on. */
export async function isolated() {
  if (globalThis.crossOriginIsolated) { sessionStorage.removeItem('engine-headers'); return true; }
  if (!navigator.serviceWorker || sessionStorage.getItem('engine-headers')) return false;
  const controlled = new Promise(ok => navigator.serviceWorker.addEventListener('controllerchange', ok, { once: true }));
  await navigator.serviceWorker.register('engine_headers.js');
  if (!navigator.serviceWorker.controller) await controlled;
  sessionStorage.setItem('engine-headers', '1');
  location.reload();
  return new Promise(() => {});
}

/** Starts the program `name` on `canvas`. `files` is the page's `engineFiles`. */
export async function run(name, canvas, files, say) {
  const program = await WebAssembly.compileStreaming(fetch(`${name}_bg.wasm`));
  const dark = matchMedia('(prefers-color-scheme: dark)').matches;
  let size = { width: 0, height: 0, cssWidth: 0, cssHeight: 0, scale: devicePixelRatio };
  const bounds = () => { const r = canvas.getBoundingClientRect(); return { x: r.x, y: r.y }; };
  const measure = entry => {
    const box = entry?.devicePixelContentBoxSize?.[0], css = canvas.getBoundingClientRect(), scale = devicePixelRatio;
    return { width: box?.inlineSize ?? Math.round(css.width * scale), height: box?.blockSize ?? Math.round(css.height * scale), cssWidth: css.width, cssHeight: css.height, scale, ...bounds() };
  };
  size = measure();
  // (What the program itself says of its end is worth more than the browser's word for it.)
  let ended = false;
  const status = text => { ended ||= text.startsWith('This program had to stop'); say(text); };
  const died = what => event => { console.error(`[engine] ${what}:`, event.message ?? event); if (!ended) status(`This program had to stop: ${event.message ?? what}`); };

  let threads = 0;
  const told = {
    thread({ memory, work, called }) {
      const worker = new Worker(import.meta.url, { type: 'module', name: `${called} ${++threads}` });
      worker.onmessage = ({ data }) => told[data.tell](data);
      worker.onerror = died(`the thread '${called}' failed`);
      worker.postMessage({ part: 'thread', name, program, memory, work });
    },
    put: ({ file, bytes }) => files.put(file, bytes),
    remove: ({ file }) => files.remove(file),
    status: ({ text }) => status(text),
    style: ({ key, value }) => { if (value === null) canvas.style.removeProperty(key); else canvas.style.setProperty(key, value); },
    focus: () => canvas.focus(),
    capture: ({ id }) => { try { canvas.setPointerCapture(id); } catch { /* (the pointer is gone, or locked) */ } },
    lock: ({ on }) => { if (on) canvas.requestPointerLock()?.catch?.(() => {}); else document.exitPointerLock(); },
    fullscreen: ({ on }) => { (on ? canvas.requestFullscreen() : document.exitFullscreen()).catch(() => {}); },
    failed: ({ text }) => { console.error(text); if (!ended) say(`This program could not start: ${text.split('\n')[0]}. The browser console may say why.`); },
  };

  // Sound: one context for all the program plays. The browser starts it when the player first
  // clicks or presses a key; while the page is hidden, and the program with it, it rests.
  const SILENT = 0, PLAYING = 1, RESTS = 2, OVER = 3;
  let sound = null;
  const heard = [];
  const tellSound = () => {
    const now = document.hidden ? RESTS : sound.state === 'running' ? PLAYING : SILENT;
    for (const state of heard) if (Atomics.load(state, 0) !== OVER) Atomics.store(state, 0, now);
  };
  const wake = () => { if (sound && !document.hidden && sound.state !== 'running') sound.resume().catch(() => {}); };
  told.sound = async ({ memory, ring, frames, rate }) => {
    try {
      if (!sound) {
        sound = new AudioContext({ sampleRate: rate });
        sound.ready = sound.audioWorklet.addModule('engine_sound.js');
        sound.onstatechange = tellSound;
        for (const type of ['pointerdown', 'pointerup', 'keydown', 'touchend']) addEventListener(type, wake, true);
        document.addEventListener('visibilitychange', () => { tellSound(); if (document.hidden) sound.suspend(); else wake(); });
      }
      await sound.ready;
      new AudioWorkletNode(sound, 'engine-sound', { numberOfInputs: 0, outputChannelCount: [2], processorOptions: { memory, ring, frames } }).connect(sound.destination);
      heard.push(new Int32Array(memory, ring, 1));
      tellSound();
    } catch (e) { console.warn('[engine] no sound:', e); }
  };

  const main = new Worker(import.meta.url, { type: 'module', name: 'engine' });
  main.onmessage = ({ data }) => told[data.tell](data);
  main.onerror = died('the program failed');
  const tell = (hear, data) => main.postMessage({ hear, ...data });
  const surface = canvas.transferControlToOffscreen();
  main.postMessage({ part: 'program', name, program, canvas: surface, size, dark, search: location.search, visible: document.visibilityState, loaded: files.loaded }, [surface]);

  // What the player does. The page's own reaction (scrolling, menus, text selection) is stopped
  // here: the program hears of it too late to say so itself.
  const event = (e, parts, more) => tell('event', { type: e.type, parts: take(e, parts), onCanvas: e.target === canvas, ...more });
  for (const type of POINTER) {
    addEventListener(type, e => {
      if (type === 'pointerdown' && e.target === canvas) { e.preventDefault(); canvas.focus(); }
      const steps = type === 'pointermove' ? (e.getCoalescedEvents?.() ?? []).map(s => take(s, POINTER_PARTS)) : [];
      event(e, POINTER_PARTS, { steps });
    });
  }
  for (const type of ['keydown', 'keyup']) addEventListener(type, e => { if (e.target === canvas) e.preventDefault(); event(e, KEY_PARTS); });
  addEventListener('wheel', e => { if (e.target === canvas) e.preventDefault(); event(e, WHEEL_PARTS); }, { passive: false });
  for (const type of ['touchstart', 'touchend', 'contextmenu']) canvas.addEventListener(type, e => e.preventDefault(), { passive: false });
  for (const type of ['focus', 'blur']) canvas.addEventListener(type, e => event(e, []));
  for (const type of ['pageshow', 'pagehide']) addEventListener(type, e => event(e, ['persisted']));
  document.addEventListener('visibilitychange', () => tell('visible', { state: document.visibilityState }));
  for (const [type, of] of [['pointerlockchange', 'pointerLockElement'], ['fullscreenchange', 'fullscreenElement']]) {
    document.addEventListener(type, () => tell('holds', { type, of, on: document[of] === canvas }));
  }
  const watch = new ResizeObserver(entries => tell('size', { size: measure(entries.at(-1)) }));
  try { watch.observe(canvas, { box: 'device-pixel-content-box' }); } catch { watch.observe(canvas); }
  const scale = () => matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener('change', () => { tell('size', { size: measure() }); scale(); }, { once: true });
  scale();
}

// ---------------------------------------------------------------- in every worker

const page = (tell, data, give) => postMessage({ tell, ...data }, give ?? []);

/** What the program calls by name (engine/src/platform). */
function serve(loaded) {
  globalThis.engineThreads = { start: (memory, work, called) => page('thread', { memory, work, called }) };
  globalThis.engineFiles = {
    loaded,
    put: (file, bytes) => page('put', { file, bytes }, [bytes.buffer]),
    remove: file => page('remove', { file }),
  };
  globalThis.engineSound = { open: (memory, ring, frames, rate) => page('sound', { memory: memory.buffer, ring, frames, rate }) };
  globalThis.engineStatus = text => page('status', { text });
}

async function thread({ name, program, memory, work }) {
  serve([]);
  const p = await import(`./${name}.js`);
  const exports = await p.default({ module_or_path: program, memory, thread_stack_size: STACK });
  p.engine_thread(work);
  exports.__wbindgen_thread_destroy();
  close();
}

// ---------------------------------------------------------------- the program's worker

/** Puts up a page's names for a program that expects a window, a document and a canvas. They hold
 * what winit 0.30 and the engine ask for, and answer from what the page told. */
function stage({ canvas, size, dark, search, visible }) {
  const define = (on, values) => { for (const [k, value] of Object.entries(values)) Object.defineProperty(on, k, { value, writable: true, configurable: true }); };
  const kind = is => class { static [Symbol.hasInstance](x) { return is(x); } };
  const later = f => queueMicrotask(f);

  const status = { hidden: false, focus() {}, get textContent() { return ''; }, set textContent(text) { page('status', { text: this.hidden ? '' : text }); } };
  const styles = {};
  const style = {
    setProperty(key, value) { styles[key] = value; page('style', { key, value }); },
    removeProperty(key) { delete styles[key]; page('style', { key, value: null }); return ''; },
    getPropertyValue: key => styles[key] ?? '',
  };
  const computed = {
    getPropertyValue(key) {
      switch (key) {
        case 'width': return `${size.cssWidth}px`;
        case 'height': return `${size.cssHeight}px`;
        case 'display': return 'block';
        case 'writing-mode': return 'horizontal-tb';
        case 'box-sizing': return 'content-box';
        default: return '0px';
      }
    },
  };
  define(canvas, {
    style,
    setAttribute() {}, getAttribute: () => null, removeAttribute() {},
    focus: () => page('focus'), blur() {},
    setPointerCapture: id => page('capture', { id }), releasePointerCapture() {},
    requestPointerLock: () => page('lock', { on: true }),
    requestFullscreen: async () => page('fullscreen', { on: true }),
    getBoundingClientRect: () => ({ x: size.x, y: size.y, left: size.x, top: size.y, width: size.cssWidth, height: size.cssHeight }),
  });

  const document = new EventTarget();
  define(document, {
    visibilityState: visible, pointerLockElement: null, fullscreenElement: null,
    body: { appendChild: e => e },
    contains: () => true,
    getElementById: id => ({ 'engine': canvas, 'engine-status': status })[id] ?? null,
    createElement: () => new OffscreenCanvas(1, 1),
    exitPointerLock: () => page('lock', { on: false }),
    exitFullscreen: async () => page('fullscreen', { on: false }),
  });

  // The program's canvas is the only thing whose size is watched.
  const watching = new Set(), queries = new Set();
  const entry = () => ({ devicePixelContentBoxSize: [{ inlineSize: size.width, blockSize: size.height }], contentRect: { width: size.cssWidth, height: size.cssHeight } });
  define(globalThis, {
    Window: kind(x => x === globalThis),
    HTMLElement: kind(x => x === canvas || x === status),
    HTMLCanvasElement: kind(x => x instanceof OffscreenCanvas),
    document,
    location: { search, href: self.location.href, origin: self.location.origin },
    getComputedStyle: () => computed,
    ResizeObserverEntry: class { get devicePixelContentBoxSize() { return null; } },
    ResizeObserver: class {
      constructor(f) { this.f = f; }
      observe() { watching.add(this); later(() => watching.has(this) && this.f([entry()], this)); }
      unobserve() { watching.delete(this); }
      disconnect() { watching.delete(this); }
    },
    IntersectionObserver: class {
      constructor(f) { this.f = f; }
      observe() { later(() => this.f([{ isIntersecting: true }], this)); }
      disconnect() {}
    },
    matchMedia(media) {
      const query = { media, matches: media.includes('resolution') || (media.includes('dark') && dark), heard: new Set, addListener: f => { query.heard.add(f); queries.add(query); }, removeListener: f => { query.heard.delete(f); queries.delete(query); } };
      return query;
    },
  });
  Object.defineProperty(globalThis, 'devicePixelRatio', { get: () => size.scale, configurable: true });

  const dispatch = (on, type, parts) => { const e = new Event(type, { cancelable: true }); define(e, parts); on.dispatchEvent(e); };
  const hear = {
    event({ type, parts, onCanvas, steps }) {
      if (steps) { const all = steps.length ? steps : [parts]; parts.getCoalescedEvents = () => all.map(s => ({ ...s, preventDefault() {} })); }
      if (onCanvas) dispatch(canvas, type, parts);
      if (type !== 'focus' && type !== 'blur') dispatch(globalThis, type, parts);
    },
    size({ size: now }) {
      const scaled = now.scale !== size.scale;
      size = now;
      if (scaled) for (const q of [...queries]) if (q.media.includes('resolution')) { q.matches = false; for (const f of [...q.heard]) f(); }
      for (const w of [...watching]) w.f([entry()], w);
    },
    visible({ state }) { document.visibilityState = state; dispatch(document, 'visibilitychange', {}); },
    holds({ type, of, on }) { document[of] = on ? canvas : null; dispatch(document, type, {}); },
  };
  return ({ data }) => hear[data.hear]?.(data);
}

async function program(message) {
  serve(message.loaded);
  const told = stage(message);
  const heard = [];
  self.onmessage = e => heard.push(e);
  const p = await import(`./${message.name}.js`);
  await p.default({ module_or_path: message.program, thread_stack_size: STACK });
  if (!globalThis.engineStarted) page('status', { text: 'This program ended before it opened its window. The browser console may say why.' });
  self.onmessage = told;
  heard.forEach(told);
}

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {
  self.onmessage = ({ data }) => (data.part === 'thread' ? thread(data) : program(data)).catch(e => page('failed', { text: String(e?.stack ?? e) }));
}
