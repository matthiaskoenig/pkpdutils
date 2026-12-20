/** Exercise the deployed Python worker and rendered charts in Chrome. */
import assert from "node:assert/strict";
import {chromium} from "playwright-core";

const browser = await chromium.launch({channel: "chrome"});
try {
  const page = await browser.newPage();
  const errors = [];
  const scipy = [];
  page.on("request", request => {
    if (request.url().includes("/scipy-")) scipy.push(request.url());
  });
  page.on("pageerror", error => errors.push(error.message));
  const pad = page.locator("python-scratchpad").first();
  const select = pad.locator("select");
  const code = pad.locator(".cm-content");
  const alert = pad.locator("[role=alert]");
  const plot = pad.locator("time-plot");
  const status = pad.locator("[role=status]");
  async function result() {
    await pad.locator('[data-outcome="ok"],[data-outcome="issues"]').waitFor({timeout: 150000});
    if (await alert.isVisible()) throw new Error(await alert.innerText());
    assert.match(await status.innerText(), /Run complete/);
  }
  async function replace(text) {
    await code.press("Control+a");
    await page.keyboard.insertText(text);
  }
  await page.goto(process.argv[2], {waitUntil: "domcontentloaded"});
  await result();
  assert.equal(scipy.length, 0, "NCA should not download SciPy");
  const original = await code.innerText();
  const examples = await select.locator("option").allTextContents();
  assert.ok(examples.length >= 2);
  assert.ok(await code.locator(".tok-keyword").count());
  assert.ok(await pad.locator(".sp-lab a").count() >= 3);
  assert.ok(await pad.locator("[data-live]").isChecked());
  const screen = pad.locator("[data-screen]");
  await screen.click();
  await pad.locator("[data-screen][aria-pressed=true]").waitFor();
  let charts = 0;
  for (const name of examples) {
    await select.selectOption({label: name});
    await result();
    if (name === "Oral caffeine exposure") {
      // Check the Rust-WASM result against the native reference, not just the SVG.
      await pad.locator("[data-tab=table]").click();
      const exposure = pad.locator("tbody tr").filter({
        has: page.getByRole("cell", {name: "auc_last", exact: true}),
      });
      assert.equal(await exposure.getByRole("cell").nth(1).innerText(), "22.6665");
      await pad.locator("[data-tab=plot]").click();
    }
    if (await plot.count()) {
      charts++;
      const chart = plot.first();
      await chart.locator(":scope > svg").waitFor();
      await chart.getByRole("button", {name: "Zoom in"}).click();
      await chart.getByRole("button", {name: "Reset", exact: false}).click();
      await chart.locator(":scope > svg").hover();
      assert.ok(await chart.locator("output").innerText());
    }
    console.log("Ran", name);
  }
  assert.ok(charts);
  await screen.click();
  await select.selectOption({label: examples[0]});
  await result();
  await replace(original + '\nprint("live edit")');
  await result();
  await pad.locator("[data-tab=messages]").click();
  assert.match(await pad.locator("[data-panel=messages]").innerText(), /live edit/);
  await replace('raise ValueError("Check <script>")');
  await alert.waitFor();
  assert.match(await alert.innerText(), /ValueError/);
  assert.equal(await alert.locator("script").count(), 0);
  await pad.locator("[data-reset]").click();
  await result();
  await pad.locator("[data-live]").uncheck();
  await replace('print("manual")');
  assert.match(await status.innerText(), /Live paused/);
  await code.press("Control+Enter");
  await result();
  assert.match(await pad.locator("[data-panel=messages]").innerText(), /manual/);
  assert.equal(scipy.length, 1, "The fit examples should share a single SciPy download");
  assert.deepEqual(errors, []);
  console.log("Verified live edits, interactive plots, full screen, tracebacks and manual runs.");
} finally {
  await browser.close();
}
