// Runs the Savant engine under Pyodide, off the main thread so the page stays responsive.
let pyodide = null;
let runner = null;

async function boot(manifest) {
  const base = `https://cdn.jsdelivr.net/pyodide/v${manifest.pyodide}/full/`;
  const { loadPyodide } = await import(`${base}pyodide.mjs`);
  post({ type: "progress", text: "Starting Python" });
  pyodide = await loadPyodide({ indexURL: base });
  post({ type: "progress", text: "Loading polars, numpy and scipy" });
  await pyodide.loadPackage(["polars", "numpy", "scipy"]);
  post({ type: "progress", text: "Installing the Savant engine" });
  const wheel = await fetch(new URL(manifest.wheel, self.location.href));
  if (!wheel.ok) throw new Error(`could not fetch the engine wheel (${wheel.status})`);
  pyodide.unpackArchive(await wheel.arrayBuffer(), "wheel");
  runner = pyodide.runPython(
    [
      "from savant.web import run",
      "def _run(data, name, truth, runs):",
      "    return run(data.to_bytes(), name, truth, int(runs))",
      "_run",
    ].join("\n"),
  );
  post({ type: "ready", python: pyodide.runPython("import sys; sys.version.split()[0]") });
}

function post(msg) {
  self.postMessage(msg);
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "boot") {
      await boot(msg.manifest);
    } else if (msg.type === "run") {
      const started = performance.now();
      const result = runner(msg.bytes, msg.name, msg.truth ?? null, msg.stabilityRuns ?? 100);
      post({ type: "result", id: msg.id, json: result, ms: performance.now() - started });
    }
  } catch (err) {
    post({ type: "error", id: msg.id, text: String(err && err.message ? err.message : err) });
  }
};
