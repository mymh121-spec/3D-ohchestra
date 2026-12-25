// Development-server integration smoke test. Only the camera and hand observations
// are simulated. The app's own training, inference, command gates and scoring run.
import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { chromium } from 'playwright-core';
import { resolveChromePath } from './find-chrome.mjs';

await mkdir('test-results', { recursive: true });
const executablePath = resolveChromePath();
const browser = await chromium.launch({
  ...(executablePath ? { executablePath } : {}),
  headless: true,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader-webgl', '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
});
try {
  const page = await browser.newPage({ viewport: { width: 1360, height: 850 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('response', (r) => { if (!r.ok() && r.status() >= 400) errors.push(r.url()); });
  await page.goto(process.env.QA_URL || 'http://localhost:3000/', { waitUntil: 'networkidle' });
  await page.evaluate(async () => {
    const { GestureCommandModel } = await import('/modules/gestureModel.ts');
    const { GESTURE_MODEL_LABELS } = await import('/modules/gestureModelFeatures.ts');
    const model = new GestureCommandModel();
    await model.clearSamples();
    for (const [i, label] of GESTURE_MODEL_LABELS.entries()) {
      for (let k = 0; k < 5; k += 1) {
        await model.addSample(label, Array.from({ length: 24 }, (_, t) =>
          Array.from({ length: 66 }, (_, j) => Math.sin(j + 0.01 * k + 0.1 * t + i * 0.6))), `session-${k % 2}`);
      }
    }
    model.dispose();
  });
  await page.reload({ waitUntil: 'networkidle' });
  const tab = (name) => page.getByRole('tab', { name, exact: true }).click();
  const click = (name) => page.getByRole('button', { name, exact: true }).click();
  await tab('학습');
  await click('모델 학습');
  await page.waitForFunction(() => document.body.textContent.includes('학습 완료 ·'), null, { timeout: 90000 });
  await tab('실험실');
  await click('LiteRT CPU');
  await page.waitForFunction(() => document.body.textContent.includes('최대 확률 차이') || document.querySelector('.lab-notice'));
  const runtime = await page.locator('.gesture-lab section').first().innerText();
  console.log(runtime);
  assert.match(runtime, /최대 확률 차이/);
  const tflite = page.waitForEvent('download');
  await click('.tflite 저장');
  assert.equal((await tflite).suggestedFilename(), 'gesture.tflite');
  await tab('입력');
  await click('카메라 켜기');
  await tab('실험실');
  await click('MediaPipe GPU');
  await page.waitForFunction(() =>
    document.querySelector('.lab-notice') || [...document.querySelectorAll('.lab-actions button')].some((b) =>
      b.textContent === 'MediaPipe GPU' && b.getAttribute('aria-pressed') === 'true'));
  console.log(await page.locator('.gesture-lab section').nth(1).innerText());
  await click('MediaPipe CPU');
  await page.waitForFunction(() => [...document.querySelectorAll('.lab-actions button')].some((b) =>
    b.textContent === 'MediaPipe CPU' && b.getAttribute('aria-pressed') === 'true'));
  await page.evaluate(async () => {
    const { HandDetection } = await import('/modules/handDetection.ts');
    let origin = 0;
    let last = '';
    HandDetection.prototype.detect = function (_video, _preview, now) {
      const label = document.querySelector('.lab-run strong')?.textContent ?? '';
      if (label !== last) { last = label; origin = now; }
      const elapsed = now - origin;
      let gesture = ({ '주먹': 'fist', '손바닥 펴기': 'open-palm', '엄지 위': 'thumb-up', '엄지 아래': 'thumb-down' })[label] || 'unknown';
      const position = { x: Math.sin(now / 280) * 0.45, y: Math.sin(now / 175) * 0.55, z: 0.4 };
      if (label.startsWith('핀치')) {
        gesture = 'pinch';
        const offset = Math.min(0.6, elapsed / 750);
        position.x = label.includes('왼쪽') ? -offset : label.includes('오른쪽') ? offset : 0;
        position.y = label.includes('위로') ? offset : label.includes('아래로') ? -offset : 0;
      }
      return {
        handCount: 1, handedness: 'Right', gesture, gestureConfidence: 1, durationMs: 0,
        modelFeatures: Array(66).fill(0.1),
        pose: { position, rotation: { x: 0, y: 0, z: 0 }, quaternion: { x: 0, y: 0, z: 0, w: 1 }, timestamp: now, confidence: 1 },
      };
    };
  });
  await click('12초 기록');
  await page.getByText('AutoSim CSV', { exact: true }).waitFor({ timeout: 22000 });
  const csv = page.waitForEvent('download');
  await click('AutoSim CSV');
  await (await csv).saveAs('test-results/hand-motion.csv');
  const apply = page.getByRole('button', { name: '필터 적용' });
  if (await apply.isEnabled()) await apply.click();
  await page.locator('.gesture-lab').screenshot({ path: 'test-results/lab.png' });
  await click('9개 과제 시작');
  await page.locator('.lab-results').waitFor({ timeout: 55000 });
  const report = await page.locator('.lab-results').innerText();
  console.log(report);
  assert.match(report, /성공 9\/9/);
  assert.match(report, /오작동 0회/);
  const download = page.waitForEvent('download');
  await click('결과 저장');
  await (await download).saveAs('test-results/gesture-report.json');
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  await tab('입력');
  assert.equal(await page.locator('.status-list dd').nth(3).innerText(), '대기');
  await click('카메라 끄기');
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
