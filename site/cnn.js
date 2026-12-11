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
        out[(f * H + i) * W + j] = s > 0 ? s : 0;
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

export function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
