// Shared by both pages: theme, the top bar and one reveal per section.

const root = document.documentElement;

function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch {
    return null;
  }
  return null;
}

export function setTheme(theme) {
  root.dataset.theme = theme;
  store("savant-theme", theme);
  document.dispatchEvent(new CustomEvent("themechange", { detail: theme }));
}

export function initChrome() {
  const btn = document.querySelector(".theme-btn");
  if (btn) {
    btn.addEventListener("click", () => {
      const next = root.dataset.theme === "dark" ? "light" : "dark";
      if (document.startViewTransition && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
        document.startViewTransition(() => setTheme(next));
      } else setTheme(next);
    });
  }
  const bar = document.querySelector(".bar");
  const onScroll = () => bar && bar.classList.toggle("scrolled", window.scrollY > 8);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          e.target.classList.add("in");
          io.unobserve(e.target);
        }
      }
    },
    { threshold: 0.18 },
  );
  document.querySelectorAll(".page-head h1, .section-head h2, .hero h1").forEach(splitWords);
  document.querySelectorAll(".reveal, .viz").forEach((n) => io.observe(n));
  document.querySelectorAll(".skills, .checks, .plan-notes, .loop").forEach((n) => stagger(n, io));
  // Titles outside a revealed section rise as soon as the page is ready.
  requestAnimationFrame(() =>
    requestAnimationFrame(() => document.querySelectorAll(".page-head .wi, .hero .wi").forEach((n) => n.classList.add("in"))),
  );
  tieAll();
  return io;
}

// Marks a list so its items enter one after another, once, when it first comes into view.
export function stagger(list, io) {
  if (!list) return;
  [...list.children].forEach((c, k) => c.style.setProperty("--k", Math.min(k, 8)));
  list.classList.add("stagger");
  io.observe(list);
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "style") node.setAttribute("style", v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

// Counts a number up when it is first shown.
export function ticker(node, to, { digits = 0, suffix = "", ms = 1000 } = {}) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || !Number.isFinite(to)) {
    node.textContent = Number.isFinite(to) ? to.toLocaleString(undefined, { maximumFractionDigits: digits }) + suffix : "–";
    return;
  }
  const t0 = performance.now();
  const step = (now) => {
    const p = Math.min(1, (now - t0) / ms);
    const e = 1 - (1 - p) ** 4;
    node.textContent = (to * e).toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits }) + suffix;
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

export function css(name) {
  return getComputedStyle(root).getPropertyValue(name).trim();
}

// Splits a headline into words that rise in one after another, once, on load.
// Splits a heading into words that rise from a clipping line. The last two words share one
// span, so a heading never ends on a single word.
export function splitWords(node) {
  if (!node || node.dataset.split) return;
  const text = node.textContent.trim().replace(/\s+/g, " ");
  const words = text.split(" ");
  if (words.length > 2) words.splice(-2, 2, `${words.at(-2)}\u00a0${words.at(-1)}`);
  node.dataset.split = "1";
  node.setAttribute("aria-label", text);
  node.replaceChildren(
    ...words.flatMap((w, i) => {
      const span = el("span", { class: "w", "aria-hidden": "true" }, el("span", { class: "wi", style: `--i:${i}`, text: w }));
      return i < words.length - 1 ? [span, " "] : [span];
    }),
  );
}

// Joins the last two words of a block with a no-break space, so it never ends on one word.
export function tieLast(node) {
  if (!node || node.dataset.split || node.dataset.tied) return;
  const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
  let last = null;
  while (walker.nextNode()) if (walker.currentNode.textContent.trim()) last = walker.currentNode;
  if (!last) return;
  const t = last.textContent.replace(/\s+$/, "");
  const i = t.lastIndexOf(" ");
  if (i > 0) last.textContent = `${t.slice(0, i)}\u00a0${t.slice(i + 1)}`;
  node.dataset.tied = "1";
}

export function tieAll(scope = document) {
  scope.querySelectorAll("h1, h2, h3, h4, .lede, .section-head p, .page-head > p, .note, figcaption span").forEach(tieLast);
}
