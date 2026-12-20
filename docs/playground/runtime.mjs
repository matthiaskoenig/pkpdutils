// The generated manifest, wheels, worker and modules all come from the same site.
export async function loadRuntime({base, progress}) {
  async function resource(name) {
    const response = await fetch(new URL(name, base));
    if (!response.ok) throw new Error(`Could not load ${name} (HTTP ${response.status}).`);
    return response;
  }

  progress("Loading Python and the Rust NCA kernel…");
  const [py, core, manifest, bridge, runner] = await Promise.all([
    import(new URL("pyodide.mjs", base)).then(({loadPyodide}) => loadPyodide({indexURL: base.href})),
    import(new URL("core/loader.mjs", base)).then(async ({createRuntime}) =>
      createRuntime({module: await (await resource("core/runtime/pkpdutils-core.wasm")).arrayBuffer()})),
    resource("runtime.json").then(r => r.json()),
    resource("pkpdutils_core.py").then(r => r.text()),
    resource("runner.py").then(r => r.text()),
  ]);
  if (py.version !== manifest.pyodide) throw new Error("Runtime changed. Refresh this page.");
  progress("Loading pkpdutils, NumPy and pandas…");
  await py.loadPackage(manifest.wheels.map(w => new URL(w, base).href));
  py.registerJsModule("_pkpdutils_wasm", {
    version: manifest.core,
    analyze(request) {
      try {
        const {header, values} = core.analyze(request);
        return {error: null, header: JSON.stringify(header), values};
      } catch (error) {
        return {error: error.message, kind: error.kind};
      }
    },
  });
  const site = py.runPython("__import__('sysconfig').get_path('purelib')");
  py.FS.writeFile(`${site}/pkpdutils_core.py`, bridge);
  py.runPython(runner);
  const run = py.globals.get("run_cell");
  const needsSciPy = py.globals.get("needs_scipy");
  let loaded = false;
  return async source => {
    if (!loaded && needsSciPy(source)) {
      progress("Loading SciPy for fitting and statistics…");
      await py.loadPackage(manifest.scipy.map(w => new URL(w, base).href));
      loaded = true;
    }
    return JSON.parse(run(source));
  };
}
