// Browser acceptance on the running workbench. Supply a real video and installed Chrome.
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');

async function verify(video, base) {
  const browser = await chromium.launch({channel: 'chrome', headless: true});
  const page = await browser.newPage({viewport: {width: 1440, height: 940}, deviceScaleFactor: 1});
  page.setDefaultTimeout(20000);
  const requests = [];
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', res => {
    if (res.url().includes('/api/')) {
      requests.push([res.request().method(), new URL(res.url()).pathname, res.status(), res.headers()['content-type']]);
    }
  });
  const digest = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
  try {
    await page.goto(base);
    const chooser = page.waitForEvent('filechooser');
    await page.locator('#chooseVideo').click();
    await (await chooser).setFiles(video);
    await page.waitForURL(/#scene\/[0-9a-f]{32}$/);
    const id = page.url().split('/').pop();
    const endpoint = new URL('/api/jobs/' + id, base).href;
    const dir = path.resolve('outputs/acceptance', id);
    await fs.mkdir(dir, {recursive: true});
    const startedAt = Date.now();
    await page.locator('#startReconstruction').click();
    console.log('Started', id, dir);
    const states = [];
    for (;;) {
      const response = await page.request.get(endpoint);
      assert.equal(response.status(), 200);
      const job = await response.json();
      if (states.at(-1)?.stage !== job.stage) states.push({stage: job.stage, seconds: (Date.now() - startedAt)/1000});
      if (job.status === 'completed') break;
      if (job.status === 'failed' || Date.now() - startedAt > 3600000) throw Error(JSON.stringify(job));
      await page.waitForTimeout(1000);
    }
    const job = await (await page.request.get(endpoint)).json();
    assert.equal(job.name, path.basename(video));
    assert.equal(job.model_url, '/api/jobs/' + id + '/model.ply');
    const canvas = page.locator('#viewerHost canvas[data-loaded=true]');
    await canvas.waitFor({timeout: 120000});
    await page.waitForTimeout(1200);
    await page.screenshot({path: path.join(dir, 'scene.png'), fullPage: true});
    const atStart = await canvas.screenshot({path: path.join(dir, 'web-camera.png')});
    const bounds = await canvas.boundingBox();
    const x = bounds.x + bounds.width/2, y = bounds.y + bounds.height/2;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + bounds.width * .065, y + 3, {steps: 12});
    await page.mouse.up();
    await page.waitForTimeout(700);
    const rotated = await canvas.screenshot({path: path.join(dir, 'rotated.png')});
    assert.notEqual(digest(atStart), digest(rotated), 'Drag must change rendered pixels');
    await page.mouse.wheel(0, -85);
    await page.waitForTimeout(500);
    const zoomed = await canvas.screenshot();
    assert.notEqual(digest(rotated), digest(zoomed), 'Zoom must change rendered pixels');
    await page.locator('#resetView').click();
    await page.waitForTimeout(650);
    await canvas.screenshot({path: path.join(dir, 'reset.png')});
    await page.reload();
    await canvas.waitFor({timeout: 120000});
    await page.locator('#sceneBack').click();
    await page.locator('#recentScenes a[href="#scene/' + id + '"]').click();
    await canvas.waitFor({timeout: 120000});
    assert(!requests.some(r=>r[1].includes('/banana/assets/')), 'User model must come from its own scene');
    assert(requests.some(r=>r[1] === job.model_url && r[2] === 200));
    await page.locator('#navCompare').click();
    const views = [];
    for (const frame of ['08', '15', '08']) {
      const key = 'frame_000' + frame;
      await page.locator('[data-frame="' + key + '"]').click();
      await page.waitForFunction(name => document.getElementById('compareTitle').textContent === name &&
        [...document.querySelectorAll('#imageGrid img')].length === 3 &&
        [...document.querySelectorAll('#imageGrid img')].every(image => image.src.includes('/' + name + '/') && image.complete && image.naturalWidth > 0), key);
      const scores = await page.locator('#imageGrid .score-values strong').allTextContents();
      assert.deepEqual(scores, frame === '15' ? ['20.8323 dB', '21.0116 dB'] : ['21.9339 dB', '22.2583 dB']);
      views.push({frame, scores, images: await page.locator('#imageGrid img').evaluateAll(images=>images.map(im=>im.src))});
      if (frame === '15') await page.screenshot({path: path.join(dir, 'frame-15.png'), fullPage: true});
    }
    for (const arm of ['A','B']) {
      await page.getByRole('link', {name: '打开模型 ' + arm, exact: true}).click();
      await canvas.waitFor();
      assert(requests.some(r => r[1] === '/api/banana/assets/' + arm + '/model.ply' && r[2] === 200));
      await page.locator('#sceneBack').click();
      await page.locator('#imageGrid img').first().waitFor();
    }
    assert.deepEqual(errors, [], 'Uncaught browser errors');
    await fs.writeFile(path.join(dir, 'browser.json'), JSON.stringify({base, id, job, states, views, requests, errors}, null, 2));
    console.log('Verified', endpoint, job.metrics);
  } finally {
    await browser.close();
  }
}
if (!process.argv[2]) throw Error('Usage: node scripts/verify_workbench.cjs /path/to/input.MOV [base URL]');
verify(path.resolve(process.argv[2]), process.argv[3] || 'http://127.0.0.1:8766/').catch(error => {
  console.error(error);
  process.exitCode = 1;
});
