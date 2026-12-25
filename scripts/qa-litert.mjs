import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';
import { resolveChromePath } from './find-chrome.mjs';

const server = await createServer({
  configFile: false, logLevel: 'error', appType: 'custom',
  cacheDir: 'node_modules/.vite-qa',
  resolve: { alias: { '@': process.cwd() } },
  optimizeDeps: { entries: [], include: ['@litertjs/core', '@tensorflow/tfjs', 'flatbuffers'] },
  server: { host: '127.0.0.1', port: 0 },
});
server.middlewares.use('/test', (_req, res) => {
  res.setHeader('Content-Type', 'text/html');
  res.end('<!doctype html><link rel="icon" href="data:,"><title>LiteRT parity</title>');
});
let browser;
try {
  await server.listen();
  const executablePath = resolveChromePath();
  browser = await chromium.launch({
    ...(executablePath ? { executablePath } : {}),
    headless: true,
    args: ['--enable-unsafe-swiftshader', '--enable-unsafe-webgpu', '--use-angle=swiftshader-webgl'],
  });
  const page = await browser.newPage();
  page.on('pageerror', console.error);
  page.on('console', (m) => { if (m.type() === 'error' && !/^(INFO|WARNING):/.test(m.text())) console.error(m.text()); });
  await page.goto(server.resolvedUrls.local[0] + 'test');
  const results = await page.evaluate(async () => {
    const { createGestureCommandTcn } = await import('/modules/gestureModel.ts');
    const { exportTcn } = await import('/modules/tcnExport.ts');
    const { LiteGesture } = await import('/modules/liteGesture.ts');
    const tf = await import('/node_modules/.vite-qa/deps/@tensorflow_tfjs.js');
    await tf.setBackend('cpu');
    const model = createGestureCommandTcn(tf);
    const x = tf.randomUniform([3, 24, 66], -1, 1, 'float32', 11);
    const y = tf.oneHot(tf.tensor1d([0, 3, 7], 'int32'), 9);
    await model.fit(x, y, { epochs: 1 });
    const reference = model.predict(x).dataSync();
    const bytes = exportTcn(model);
    const cpu = await LiteGesture.open(bytes, 'wasm');
    const deltas = [];
    for (let i = 0; i < 3; i += 1) {
      const output = await cpu.predict(x.dataSync().slice(i * 1584, (i + 1) * 1584));
      deltas.push(...output.map((v, j) => Math.abs(v - reference[i * 9 + j])));
    }
    cpu.dispose();
    const legacy = tf.sequential();
    legacy.add(tf.layers.conv1d({ inputShape: [24, 66], filters: 48, kernelSize: 5, padding: 'same', activation: 'relu' }));
    legacy.add(tf.layers.conv1d({ filters: 64, kernelSize: 3, padding: 'same', dilationRate: 2, activation: 'relu' }));
    legacy.add(tf.layers.globalAveragePooling1d({}));
    legacy.add(tf.layers.dense({ units: 64, activation: 'relu' }));
    legacy.add(tf.layers.dense({ units: 9, activation: 'softmax' }));
    const old = await LiteGesture.open(exportTcn(legacy), 'wasm');
    const oldRef = legacy.predict(x).dataSync();
    const oldOutput = await old.predict(x.dataSync().slice(0, 1584));
    const legacyDelta = Math.max(...oldOutput.map((v, i) => Math.abs(v - oldRef[i])));
    old.dispose();
    let gpuDelta = null;
    let gpuStatus = 'ok';
    try {
      const gpu = await LiteGesture.open(bytes, 'webgpu');
      const output = await gpu.predict(x.dataSync().slice(0, 1584));
      gpuDelta = Math.max(...output.map((v, i) => Math.abs(v - reference[i])));
      gpu.dispose();
    } catch (error) {
      gpuStatus = String(error);
    }
    return { params: model.countParams(), bytes: bytes.length, maxDelta: Math.max(...deltas), values: deltas.length, legacyDelta, gpuDelta, gpuStatus };
  });
  console.log(results);
  assert.equal(results.values, 27);
  assert.ok(results.maxDelta < 0.0001);
  assert.ok(results.legacyDelta < 0.0001);
  if (results.gpuDelta !== null) assert.ok(results.gpuDelta < 0.001);
} finally {
  await browser?.close();
  await server.close();
}
