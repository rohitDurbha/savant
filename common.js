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
  document.querySelectorAll(".reveal, .viz").forEach((n) => io.observe(n));
  return io;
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
export function splitWords(node) {
  if (!node) return;
  const words = node.textContent.trim().split(/\s+/);
  node.setAttribute("aria-label", node.textContent.trim());
  node.replaceChildren(
    ...words.flatMap((w, i) => {
      const span = el("span", { class: "w", style: `--i:${i}`, "aria-hidden": "true", text: w });
      return i < words.length - 1 ? [span, " "] : [span];
    }),
  );
}
