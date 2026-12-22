/* MLPath Python runner: Pyodide in a Web Worker, so a long or stuck run
   can be stopped without freezing the page. */
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';
importScripts(PYODIDE + 'pyodide.js');
const PRELUDE = `
import asyncio as _aio, warnings as _w
_w.filterwarnings('ignore', message='(?s).*Pyarrow')
def _mlpath_run(coro, **kw):
    # drives coroutines that only await asyncio.sleep(0), which is all the labs use
    try:
        while True:
            if coro.send(None) is not None:
                raise RuntimeError("this code needs a real event loop; run it with python on your computer")
    except StopIteration as e:
        return e.value
_aio.run = _mlpath_run
`;
let py = null;
async function ready() {
  if (!py) {
    py = await loadPyodide({ indexURL: PYODIDE });
    py.setStdout({ batched: (s) => postMessage({ out: s }) });
    py.setStderr({ batched: (s) => postMessage({ out: s }) });
    await py.runPythonAsync(PRELUDE);
  }
  return py;
}
onmessage = async (e) => {
  const { code } = e.data;
  try {
    postMessage({ status: 'Loading Python…' });
    const p = await ready();
    postMessage({ status: 'Loading packages…' });
    await p.loadPackagesFromImports(code, { messageCallback: () => {} });
    postMessage({ status: 'Running…' });
    const ns = p.globals.get('dict')();
    ns.set('__name__', '__main__');
    await p.runPythonAsync(code, { globals: ns });
    ns.destroy();
    postMessage({ done: true });
  } catch (err) {
    const msg = String(err.message || err);
    const tb = msg.split('\n');
    const i = tb.findIndex((l) => l.includes('File "<exec>"'));
    postMessage({ out: i >= 0 ? 'Traceback (most recent call last):\n' + tb.slice(i).join('\n') : msg });
    postMessage({ done: true, error: true });
  }
};
