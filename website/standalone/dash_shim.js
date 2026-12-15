// Minimal stand-in for the Claude dashboard runtime ("dash"), so index.html runs as a plain web page.
// Provides dash.data, dash.calc, dash.draw and dash.colors. Data comes from window.IC_DATA,
// which build_standalone.py fills with the two JSON files.
(() => {
  const store = {};
  for (const [name, file] of Object.entries(window.IC_DATA || {})) {
    store[name] = { status: 'ok', data: Array.isArray(file) ? file : file.rows };   // the JSON files are {"rows": [...]}
  }

  const draws = new Map();
  let ready = false;

  const run = (name) => {
    const fn = draws.get(name);
    if (!fn) return;
    for (const el of document.querySelectorAll(`[data-draw="${name}"]`)) {
      try { fn(el); } catch (err) { console.error(`draw "${name}" failed`, err); }
    }
  };

  window.dash = {
    colors: ['#2a78d6', '#e07b39', '#3a9e6e', '#b24fa8', '#c9a227', '#5b6bd6', '#d0545b', '#2fa3b0'],

    data(name) {
      return store[name] || { status: 'loading', data: null };
    },

    calc(name, { inputs, fn }) {
      const missing = inputs.filter((i) => !store[i] || store[i].status !== 'ok');
      if (missing.length) { store[name] = { status: 'error', data: null }; return; }
      try {
        store[name] = { status: 'ok', data: fn(...inputs.map((i) => store[i].data)) };
      } catch (err) {
        console.error(`calc "${name}" failed`, err);
        store[name] = { status: 'error', data: null };
      }
    },

    // dash.draw(name, fn) registers a drawing function; dash.draw(name) redraws it.
    draw(name, fn) {
      if (fn) { draws.set(name, fn); if (ready) run(name); return; }
      if (ready) run(name);
    },
  };

  // Draw everything once all the page's scripts have run (some draw functions use helpers defined later).
  document.addEventListener('DOMContentLoaded', () => {
    ready = true;
    for (const name of draws.keys()) run(name);
  });

  let t;
  window.addEventListener('resize', () => {
    clearTimeout(t);
    t = setTimeout(() => { for (const name of draws.keys()) run(name); }, 150);
  });
})();
