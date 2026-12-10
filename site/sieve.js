// The sieve shows every test Savant ran falling through its checks.
// Counts come from the engine's own ledger, so the picture is the real run.

export const GATES = [
  { key: "fdr", label: "Could be chance" },
  { key: "effect", label: "Too small to matter" },
  { key: "leakage", label: "Too perfect to trust" },
  { key: "confirmation", label: "Failed on held-back rows" },
  { key: "stability", label: "Unstable when resampled" },
  { key: "explained", label: "Explained by time or blank zeros" },
];

const MAX_DOTS = 420;
const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function rand(a, b) {
  return a + Math.random() * (b - a);
}

export function countsFromResult(r) {
  const d = r.dropped || {};
  const findings = r.findings || [];
  const leak = findings.filter((f) => f.status === "leakage").length;
  const kept = findings.filter((f) => f.status === "confirmed").length;
  const explained = (d.time || 0) + (d.zeros || 0);
  const tests = r.tests || 0;
  const gates = [d.fdr || 0, d.effect || 0, leak, d.confirmation || 0, d.stability || 0, explained];
  const leads = Math.max(0, tests - gates.reduce((a, b) => a + b, 0) - kept);
  return { tests, gates, kept, leads };
}

export class Sieve {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.dots = [];
    this.counts = null;
    this.shown = null;
    this.flash = GATES.map(() => 0);
    this.mode = "idle";
    this.raf = 0;
    this.last = 0;
    this.colors = {};
    this.readColors();
    new ResizeObserver(() => this.resize()).observe(canvas);
    document.addEventListener("themechange", () => {
      this.readColors();
      this.draw();
    });
    this.resize();
    if (document.fonts) document.fonts.ready.then(() => this.draw());
  }

  readColors() {
    for (const n of ["ink", "ink-2", "mute", "line", "keep", "keep-ink", "drop", "lead", "surface", "found"]) {
      this.colors[n] = css(`--${n}`);
    }
    this.font = css("--font");
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.w = r.width;
    this.h = r.height;
    this.canvas.width = Math.round(r.width * dpr);
    this.canvas.height = Math.round(r.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.layout();
    if (this.counts && (this.mode === "done" || reduced())) this.settle();
    this.draw();
  }

  layout() {
    const narrow = this.w < 460;
    this.top = 38;
    this.bottom = this.h - 64;
    this.labelW = narrow ? 0 : Math.min(210, this.w * 0.42);
    this.countW = 54;
    this.laneL = this.labelW + 8;
    this.laneR = this.w - this.countW;
    this.dropR = this.w - 8;
    const span = this.bottom - this.top - 34;
    this.gateY = GATES.map((_, i) => this.top + 30 + (span * (i + 0.5)) / GATES.length);
    this.narrow = narrow;
  }

  // Waiting for the engine, dots hover at the top like a queue.
  scan(label = "Reading the table") {
    this.mode = "scan";
    this.caption = label;
    this.counts = null;
    this.dots = Array.from({ length: 70 }, () => ({
      x: rand(this.laneL, this.laneR),
      y: rand(4, this.top),
      ph: rand(0, Math.PI * 2),
    }));
    this.loop();
  }

  play(counts) {
    this.counts = counts;
    this.mode = "run";
    const total = counts.tests || 0;
    const scale = total > MAX_DOTS ? MAX_DOTS / total : 1;
    const fates = [];
    // Keep at least one dot for every non-zero bucket so small groups stay visible.
    const add = (n, fate) => {
      const k = n === 0 ? 0 : Math.max(1, Math.round(n * scale));
      for (let i = 0; i < k; i++) fates.push(fate);
    };
    counts.gates.forEach((n, g) => add(n, g));
    add(counts.kept, "keep");
    add(counts.leads, "lead");
    for (let i = fates.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [fates[i], fates[j]] = [fates[j], fates[i]];
    }
    // Survivors and leads arrive last so the ending reads clearly.
    fates.sort((a, b) => (typeof a === "number" ? 0 : 1) - (typeof b === "number" ? 0 : 1));
    this.weights = { scale, perDot: counts.gates.map((n, g) => n / Math.max(1, fates.filter((f) => f === g).length)) };
    const stagger = Math.min(2200, 9 * fates.length);
    this.dots = fates.map((fate, i) => ({
      fate,
      x: rand(this.laneL + 4, this.laneR - 4),
      y: this.top - 6 - rand(0, 10),
      vy: rand(150, 230),
      delay: (i / Math.max(1, fates.length)) * stagger + rand(0, 120),
      state: "fall",
      a: 1,
      vx: 0,
    }));
    this.shown = { gates: GATES.map(() => 0), kept: 0, leads: 0 };
    this.slots();
    this.t0 = performance.now();
    if (reduced()) {
      this.settle();
      this.draw();
      return;
    }
    this.loop();
  }

  slots() {
    const keeps = this.dots.filter((d) => d.fate === "keep");
    const leads = this.dots.filter((d) => d.fate === "lead" || d.fate === 2);
    const gap = 13;
    const place = (list, x0, dir) => {
      const perRow = Math.max(1, Math.floor((this.laneR - this.laneL) / 2 / gap));
      list.forEach((d, i) => {
        d.tx = x0 + dir * (i % perRow) * gap;
        d.ty = this.bottom + 18 + Math.floor(i / perRow) * gap;
      });
    };
    const mid = (this.laneL + this.laneR) / 2;
    place(keeps, this.laneL + 8, 1);
    place(leads, this.laneR - 8, -1);
    this.mid = mid;
  }

  settle() {
    if (!this.counts) return;
    this.slots();
    for (const d of this.dots) {
      if (d.fate === "keep" || d.fate === "lead" || d.fate === 2) {
        d.x = d.tx;
        d.y = d.ty;
        d.state = "rest";
        d.a = 1;
      } else {
        d.state = "gone";
        d.a = 0;
      }
    }
    this.shown = { gates: [...this.counts.gates], kept: this.counts.kept, leads: this.counts.leads };
    this.mode = "done";
  }

  loop() {
    cancelAnimationFrame(this.raf);
    this.last = performance.now();
    const step = (now) => {
      const dt = Math.min(0.05, (now - this.last) / 1000);
      this.last = now;
      this.update(now, dt);
      this.draw(now);
      if (this.mode === "scan" || this.mode === "run") this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }

  update(now, dt) {
    this.flash = this.flash.map((f) => Math.max(0, f - dt * 2.5));
    if (this.mode !== "run") return;
    const el = now - this.t0;
    let busy = false;
    for (const d of this.dots) {
      if (el < d.delay) {
        busy = true;
        continue;
      }
      if (d.state === "fall") {
        busy = true;
        d.vy += 260 * dt;
        d.y += d.vy * dt;
        if (typeof d.fate === "number" && d.y >= this.gateY[d.fate]) {
          d.y = this.gateY[d.fate];
          this.flash[d.fate] = 1;
          this.shown.gates[d.fate] = Math.min(this.counts.gates[d.fate], this.shown.gates[d.fate] + this.weights.perDot[d.fate]);
          if (d.fate === 2) {
            d.state = "home";
          } else {
            d.state = "out";
            d.vx = rand(160, 260);
            d.vy = rand(-30, 30);
          }
        } else if (d.y >= this.bottom) {
          d.state = "home";
        }
      } else if (d.state === "out") {
        busy = true;
        d.x += d.vx * dt;
        d.y += d.vy * dt;
        d.a -= dt * 1.4;
        if (d.a <= 0 || d.x > this.dropR) d.state = "gone";
      } else if (d.state === "home") {
        busy = true;
        d.x += (d.tx - d.x) * Math.min(1, dt * 7);
        d.y += (d.ty - d.y) * Math.min(1, dt * 7);
        if (Math.abs(d.tx - d.x) + Math.abs(d.ty - d.y) < 0.6) {
          d.state = "rest";
          if (d.fate === "keep") this.shown.kept = Math.min(this.counts.kept, this.shown.kept + 1 / this.weights.scale);
          if (d.fate === "lead") this.shown.leads = Math.min(this.counts.leads, this.shown.leads + 1 / this.weights.scale);
        }
      }
    }
    if (!busy) this.settle();
  }

  draw(now = performance.now()) {
    const { ctx, w, h, colors: c } = this;
    if (!w || !h) return;
    ctx.clearRect(0, 0, w, h);
    ctx.textBaseline = "middle";

    const counts = this.counts;
    const shown = this.shown;
    const fmt = (n) => Math.round(n).toLocaleString();

    // header row
    ctx.font = `500 14px ${this.font}`;
    ctx.fillStyle = c.ink;
    ctx.textAlign = "left";
    ctx.fillText(this.mode === "scan" ? this.caption : "Tests run", this.narrow ? 0 : 0, 14);
    ctx.textAlign = "right";
    if (counts) ctx.fillText(fmt(counts.tests), w, 14);

    // gates
    GATES.forEach((g, i) => {
      const y = this.gateY[i];
      const f = this.flash[i];
      ctx.strokeStyle = f > 0 ? mix(c.line, c.drop, f) : c.line;
      ctx.lineWidth = 1 + f * 1.5;
      ctx.setLineDash([3, 5]);
      ctx.beginPath();
      ctx.moveTo(this.laneL, y);
      ctx.lineTo(this.laneR, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.font = `14px ${this.font}`;
      if (!this.narrow) {
        ctx.textAlign = "left";
        ctx.fillStyle = c.mute;
        ctx.fillText(g.label, 0, y);
      }
      if (counts) {
        const v = shown ? shown.gates[i] : 0;
        ctx.textAlign = "right";
        ctx.fillStyle = v > 0 ? (i === 2 ? c.ink : c.ink) : c.mute;
        ctx.fillText(v > 0 ? fmt(v) : "0", w, y);
      }
    });

    // floor
    ctx.strokeStyle = c.ink;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(this.laneL, this.bottom + 4);
    ctx.lineTo(this.laneR, this.bottom + 4);
    ctx.stroke();
    ctx.font = `500 14px ${this.font}`;
    ctx.textAlign = "left";
    ctx.fillStyle = c["keep-ink"];
    ctx.fillText("Held up", 0, h - 12);
    if (counts) {
      ctx.textAlign = "right";
      ctx.fillStyle = c["keep-ink"];
      const lead = counts.leads + counts.gates[2] > 0 ? `, ${fmt((shown?.leads || 0) + (shown?.gates[2] || 0))} flagged` : "";
      ctx.fillText(`${fmt(shown?.kept || 0)} kept${lead}`, w, h - 12);
    }

    // dots
    for (const d of this.dots) {
      if (this.mode === "scan") {
        const yy = d.y + Math.sin(now / 420 + d.ph) * 3;
        ctx.globalAlpha = 0.35 + 0.35 * Math.sin(now / 300 + d.ph) ** 2;
        dot(ctx, d.x, yy, 3, c.mute);
        continue;
      }
      if (d.state === "gone" || now - this.t0 < d.delay) continue;
      ctx.globalAlpha = Math.max(0, d.a);
      if (d.state === "out") dot(ctx, d.x, d.y, 3, c.drop);
      else if (d.fate === "keep" && (d.state === "home" || d.state === "rest")) {
        ctx.shadowColor = c.keep;
        ctx.shadowBlur = 12;
        dot(ctx, d.x, d.y, 4.5, c.keep);
        ctx.shadowBlur = 0;
      } else if ((d.fate === "lead" || d.fate === 2) && (d.state === "home" || d.state === "rest")) {
        dot(ctx, d.x, d.y, 4, c.lead);
      } else dot(ctx, d.x, d.y, 3, c["ink-2"]);
    }
    ctx.globalAlpha = 1;
  }
}

function dot(ctx, x, y, r, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
}

function hex(c) {
  const m = c.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(m.slice(i, i + 2), 16));
}

function mix(a, b, t) {
  try {
    const x = hex(a);
    const y = hex(b);
    return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",")})`;
  } catch {
    return b;
  }
}
