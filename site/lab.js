import { decodeWeights, forward, pgd, softmax } from "./cnn.js";
import { attackMessage, targetMessage } from "./readout.js";

const CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"];
const $ = (id) => document.getElementById(id);

function toPhoto(b64) {
  const bin = atob(b64);
  const px = new Float32Array(3072);
  for (let i = 0; i < 3072; i++) px[i] = bin.charCodeAt(i) / 255;
  return px;
}

function draw(canvas, px) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(32, 32);
  for (let k = 0; k < 1024; k++) {
    img.data[4 * k] = Math.round(px[k] * 255);
    img.data[4 * k + 1] = Math.round(px[1024 + k] * 255);
    img.data[4 * k + 2] = Math.round(px[2048 + k] * 255);
    img.data[4 * k + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawNoise(canvas, before, after) {
  const d = new Float32Array(3072);
  for (let i = 0; i < 3072; i++) d[i] = Math.min(1, Math.max(0, 0.5 + 16 * (after[i] - before[i])));
  draw(canvas, d);
}

function showTop(probs) {
  const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 3);
  $("top").innerHTML = order.map((k) =>
    `<li><span>${CLASSES[k]}</span><span class="bar"><span style="transform:scaleX(${probs[k]})"></span></span>` +
    `<span class="p">${(100 * probs[k]).toFixed(1)}%</span></li>`).join("");
  return order[0];
}

async function main() {
  const [w, wr, ph] = await Promise.all([
    fetch("data/normal_s0.json").then((r) => r.json()),
    fetch("data/pgd_s0.json").then((r) => r.json()),
    fetch("data/lab_photos.json").then((r) => r.json()),
  ]);
  const nets = { normal: decodeWeights(w), pgd: decodeWeights(wr) };
  let params = nets[$("net").value]; // a reload can restore the menu: follow it
  const photos = ph.b64.map(toPhoto);
  const grid = $("photos");
  const buttons = photos.map((px, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-pressed", "false");
    b.setAttribute("aria-label", `test photo ${ph.index[i]}, ${CLASSES[ph.label[i]]}`);
    const c = document.createElement("canvas");
    c.width = c.height = 32;
    draw(c, px);
    b.append(c);
    b.addEventListener("click", () => pick(i));
    grid.append(b);
    return b;
  });
  let current = -1;
  const eps = $("eps");
  const epsValue = () => Number(eps.value) / 255;
  let shown = null; // the method on screen ("FGSM"/"PGD"): slider and aim re-run it to match
  const showEps = () => {
    $("eps-out").textContent = `${eps.value}/255`;
    eps.setAttribute("aria-valuetext", `${eps.value}/255`);
  };
  showEps();
  const aim = $("aim");
  CLASSES.forEach((c, k) => aim.add(new Option(c, String(k))));
  eps.addEventListener("input", showEps);
  // PGD blocks for about a second (longer on phones): show a busy state first, and fold a burst
  // of slider changes (an arrow key held down) into one run with the latest settings
  let pending = 0;
  function run(method) {
    clearTimeout(pending);
    $("readout").textContent = `Running ${method}…`;
    $("panel").setAttribute("aria-busy", "true");
    $("fgsm").disabled = $("pgd").disabled = true;
    pending = setTimeout(() => {
      attack(method);
      $("panel").setAttribute("aria-busy", "false");
      $("fgsm").disabled = $("pgd").disabled = false;
    }, 60);
  }
  // re-run on release, not on every tick
  eps.addEventListener("change", () => { if (shown) run(shown); });
  aim.addEventListener("change", () => { if (shown) run(shown); });
  $("net").addEventListener("change", () => {
    params = nets[$("net").value];
    const method = shown;
    pick(current); // the new network's view of the clean photo
    if (method) run(method);
  });
  $("fgsm").addEventListener("click", () => run("FGSM"));
  $("pgd").addEventListener("click", () => run("PGD"));
  function clearAttack() {
    for (const id of ["noise", "attacked"]) $(id).getContext("2d").clearRect(0, 0, 32, 32);
    shown = null;
  }
  // the random start for PGD is fixed per photo, so the same settings always give the same result
  function start(i, e) {
    let s = ph.index[i] + 1;
    const out = new Float32Array(3072);
    for (let k = 0; k < 3072; k++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      out[k] = (s / 2 ** 32 * 2 - 1) * e;
    }
    return out;
  }
  function attack(method) {
    const i = current, label = ph.label[i], e = epsValue();
    const target = aim.value === "" ? null : Number(aim.value);
    // FGSM = one full step from the photo itself; PGD = 20 steps of e/4 from a random start
    const adv = method === "FGSM"
      ? pgd(params, photos[i], label, e, e, 1, target)
      : pgd(params, photos[i], label, e, e / 4, 20, target, start(i, e));
    drawNoise($("noise"), photos[i], adv);
    draw($("attacked"), adv);
    const before = softmax(forward(params, photos[i]));
    const after = softmax(forward(params, adv));
    const best = showTop(after);
    const was = before.indexOf(Math.max(...before));
    $("readout").textContent = target === null
      ? `${method}: ${attackMessage(CLASSES, label, was, best, eps.value)}`
      : targetMessage(CLASSES, label, was, target, best, after[best], eps.value, method);
    shown = method;
  }
  function pick(i) {
    clearTimeout(pending); // a run still waiting belongs to the previous photo
    $("panel").setAttribute("aria-busy", "false");
    $("fgsm").disabled = $("pgd").disabled = false;
    if (current >= 0) buttons[current].setAttribute("aria-pressed", "false");
    current = i;
    buttons[i].setAttribute("aria-pressed", "true");
    $("big").setAttribute("aria-label", `Test photo ${ph.index[i]}, enlarged`);
    draw($("big"), photos[i]);
    clearAttack();
    $("f-index").textContent = `#${ph.index[i]} of the 10,000 test photos`;
    $("f-true").textContent = CLASSES[ph.label[i]];
    const best = showTop(softmax(forward(params, photos[i])));
    $("readout").textContent = best === ph.label[i]
      ? `The network says ${CLASSES[best]}: right.`
      : `The network says ${CLASSES[best]}, but it is a ${CLASSES[ph.label[i]]}.`;
  }
  pick(0);
  $("fgsm").disabled = $("pgd").disabled = false;
}

main().catch((e) => { $("readout").textContent = `Could not load the network: ${e.message}`; });
