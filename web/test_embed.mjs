// Exercise the staged HTML, worker, decoder and demo data together in a browser.
import {chromium} from 'playwright';

async function checkEmbed(page, baseUrl) {
  const pageErrors = [];
  page.on('pageerror', error => pageErrors.push(error.message));
  // Pause after the first real frame to keep the CPU-only CI run small.
  await page.addInitScript(() => {
    document.addEventListener('nmr-frame', event => event.target.pause(), {once: true});
  });
  await page.goto(new URL('embed.html', baseUrl).href);
  const player = page.locator('nmr-video');
  const alert = player.getByRole('alert');
  const poster = player.locator('img.poster');
  await player.locator('canvas').waitFor();
  await page.waitForFunction(() => {
    const root = document.querySelector('nmr-video').shadowRoot;
    return root.querySelector('img.poster').hidden || !root.querySelector('[role=alert]').hidden;
  }, undefined, {timeout: 120_000});
  if (await alert.isVisible()) throw Error(await alert.textContent());
  if (await player.locator('canvas').evaluate(canvas => canvas.width !== 832 || canvas.height !== 480)) {
    throw Error('Expected the 832 × 480 Alpine Lake frame');
  }

  // The missing clip deliberately has the same basename as the cached one.
  const src = await player.getAttribute('src');
  await player.evaluate(el => el.setAttribute('src', './missing/alpine_lake.nmrl'));
  await alert.waitFor();
  if (!(await alert.textContent()).includes('HTTP 404')) throw Error(await alert.textContent());
  await player.evaluate((el, url) => el.setAttribute('src', url), src);
  await poster.waitFor({state: 'hidden', timeout: 120_000});
  await alert.waitFor({state: 'hidden'});
  await player.getByRole('button', {name: '2x'}).click();
  await page.waitForFunction(() => document.querySelector('nmr-video').stats.totalFrames === 129);
  if (await poster.isVisible()) throw Error('Slow motion restored the poster');
  if (pageErrors.length) throw Error(pageErrors.join('\n'));
}

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await checkEmbed(page, process.env.STUDIO_URL || 'http://127.0.0.1:8790/');
  console.log('Embed passed first frame, missing clip and recovery checks.');
} finally {
  await browser.close();
}
