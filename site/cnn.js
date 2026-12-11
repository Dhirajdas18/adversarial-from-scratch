// The network's forward pass in plain JavaScript, mirroring adv.net (tested against it via Node).
// A photo is a Float32Array of 3*32*32 pixels in [0, 1], channel-major like the Python model.

const MEAN = [0.49120352, 0.4817073, 0.44605586];
const STD = [0.24690396, 0.24346673, 0.2615543];

function b64ToFloat32(s) {
  const bin = typeof atob === "function" ? atob(s) : Buffer.from(s, "base64").toString("binary");
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

// {key: {shape, b64}} (little-endian float32) -> {key: Float32Array}
export function decodeWeights(obj) {
  const p = {};
  for (const [k, v] of Object.entries(obj)) p[k] = b64ToFloat32(v.b64);
  return p;
}

// 3x3 convolution, stride 1, padding 1, then ReLU
function convRelu(x, C, H, W, w, b, F) {
  return relu(conv(x, C, H, W, w, b, F));
}

function relu(z) {
  const out = new Float32Array(z.length);
  for (let i = 0; i < z.length; i++) out[i] = z[i] > 0 ? z[i] : 0;
  return out;
}

function conv(x, C, H, W, w, b, F) {
  const out = new Float32Array(F * H * W);
  for (let f = 0; f < F; f++) {
    for (let i = 0; i < H; i++) {
      for (let j = 0; j < W; j++) {
        let s = b[f];
        for (let c = 0; c < C; c++) {
          const wo = (f * C + c) * 9;
          const xo = c * H * W;
          for (let di = 0; di < 3; di++) {
            const r = i + di - 1;
            if (r < 0 || r >= H) continue;
            for (let dj = 0; dj < 3; dj++) {
              const q = j + dj - 1;
              if (q < 0 || q >= W) continue;
              s += w[wo + di * 3 + dj] * x[xo + r * W + q];
            }
          }
        }
        out[(f * H + i) * W + j] = s;
      }
    }
  }
  return out;
}

function pool(x, C, H, W) {
  const h = H / 2, w = W / 2;
  const out = new Float32Array(C * h * w);
  for (let c = 0; c < C; c++)
    for (let i = 0; i < h; i++)
      for (let j = 0; j < w; j++) {
        const o = c * H * W + 2 * i * W + 2 * j;
        out[(c * h + i) * w + j] = Math.max(x[o], x[o + 1], x[o + W], x[o + W + 1]);
      }
  return out;
}

export function forward(p, photo) {
  let h = new Float32Array(3072);
  for (let c = 0; c < 3; c++)
    for (let k = 0; k < 1024; k++) h[c * 1024 + k] = (photo[c * 1024 + k] - MEAN[c]) / STD[c];
  h = convRelu(h, 3, 32, 32, p["c1.W"], p["c1.b"], 32);
  h = pool(convRelu(h, 32, 32, 32, p["c2.W"], p["c2.b"], 32), 32, 32, 32);
  h = convRelu(h, 32, 16, 16, p["c3.W"], p["c3.b"], 64);
  h = pool(convRelu(h, 64, 16, 16, p["c4.W"], p["c4.b"], 64), 64, 16, 16);
  const logits = new Array(10);
  for (let k = 0; k < 10; k++) {
    let s = p["fc.b"][k];
    for (let i = 0; i < 4096; i++) s += p["fc.W"][k * 4096 + i] * h[i];
    logits[k] = s;
  }
  return logits;
}

// gradient through a 3x3 convolution to its input (each pixel collects from up to 9 outputs)
function convBackInput(g, C, H, W, w, F) {
  const dx = new Float32Array(C * H * W);
  for (let f = 0; f < F; f++)
    for (let i = 0; i < H; i++)
      for (let j = 0; j < W; j++) {
        const gv = g[(f * H + i) * W + j];
        if (gv === 0) continue;
        for (let c = 0; c < C; c++) {
          const wo = (f * C + c) * 9;
          const xo = c * H * W;
          for (let di = 0; di < 3; di++) {
            const r = i + di - 1;
            if (r < 0 || r >= H) continue;
            for (let dj = 0; dj < 3; dj++) {
              const q = j + dj - 1;
              if (q < 0 || q >= W) continue;
              dx[xo + r * W + q] += gv * w[wo + di * 3 + dj];
            }
          }
        }
      }
  return dx;
}

// gradient through a 2x2 max-pool: to the first maximum of each block (as NumPy and PyTorch)
function poolBack(g, x, C, H, W) {
  const dx = new Float32Array(C * H * W);
  const h = H / 2, w = W / 2;
  for (let c = 0; c < C; c++)
    for (let i = 0; i < h; i++)
      for (let j = 0; j < w; j++) {
        const o = c * H * W + 2 * i * W + 2 * j;
        const cells = [o, o + 1, o + W, o + W + 1];
        let best = cells[0];
        for (const k of cells) if (x[k] > x[best]) best = k;
        dx[best] = g[(c * h + i) * w + j];
      }
  return dx;
}

// gradient of the log loss for `label` with respect to every pixel of the photo
export function inputGrad(p, photo, label) {
  const h0 = new Float32Array(3072);
  for (let c = 0; c < 3; c++)
    for (let k = 0; k < 1024; k++) h0[c * 1024 + k] = (photo[c * 1024 + k] - MEAN[c]) / STD[c];
  const z1 = conv(h0, 3, 32, 32, p["c1.W"], p["c1.b"], 32), a1 = relu(z1);
  const z2 = conv(a1, 32, 32, 32, p["c2.W"], p["c2.b"], 32), a2 = relu(z2);
  const p1 = pool(a2, 32, 32, 32);
  const z3 = conv(p1, 32, 16, 16, p["c3.W"], p["c3.b"], 64), a3 = relu(z3);
  const z4 = conv(a3, 64, 16, 16, p["c4.W"], p["c4.b"], 64), a4 = relu(z4);
  const p2 = pool(a4, 64, 16, 16);
  const logits = new Array(10);
  for (let k = 0; k < 10; k++) {
    let s = p["fc.b"][k];
    for (let i = 0; i < 4096; i++) s += p["fc.W"][k * 4096 + i] * p2[i];
    logits[k] = s;
  }
  const dz = softmax(logits);
  dz[label] -= 1;
  let g = new Float32Array(4096);
  for (let k = 0; k < 10; k++) for (let i = 0; i < 4096; i++) g[i] += dz[k] * p["fc.W"][k * 4096 + i];
  const back = (gg, z) => { for (let i = 0; i < gg.length; i++) if (!(z[i] > 0)) gg[i] = 0; return gg; };
  g = back(poolBack(g, a4, 64, 16, 16), z4);
  g = back(convBackInput(g, 64, 16, 16, p["c4.W"], 64), z3);
  g = poolBack(convBackInput(g, 32, 16, 16, p["c3.W"], 64), a2, 32, 32, 32);
  g = back(g, z2);
  g = back(convBackInput(g, 32, 32, 32, p["c2.W"], 32), z1);
  g = convBackInput(g, 3, 32, 32, p["c1.W"], 32);
  for (let c = 0; c < 3; c++) for (let k = 0; k < 1024; k++) g[c * 1024 + k] /= STD[c];
  return g;
}

// one FGSM step: every pixel moves eps along the sign of its gradient, kept in [0, 1]
export function fgsm(p, photo, label, eps) {
  const g = inputGrad(p, photo, label);
  const out = new Float32Array(photo.length);
  for (let i = 0; i < photo.length; i++)
    out[i] = Math.min(1, Math.max(0, photo[i] + eps * Math.sign(g[i])));
  return out;
}

// PGD: `steps` sign steps of size alpha from photo + start (or the photo itself), each kept in
// [0, 1] and within eps of the photo. target = a class index (targeted) or null (untargeted).
export function pgd(p, photo, label, eps, alpha, steps, target = null, start = null) {
  const n = photo.length, sign = target === null ? 1 : -1, lab = target === null ? label : target;
  let x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = Math.min(1, Math.max(0, photo[i] + (start ? start[i] : 0)));
  for (let k = 0; k < steps; k++) {
    const g = inputGrad(p, x, lab);
    for (let i = 0; i < n; i++) {
      const v = Math.min(1, Math.max(0, x[i] + sign * alpha * Math.sign(g[i])));
      x[i] = photo[i] + Math.min(eps, Math.max(-eps, v - photo[i]));
    }
  }
  return x;
}

export function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
