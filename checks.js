// The five checks every finding passes, as counts from the engine's own ledger.

export const GATES = [
  { key: "fdr", label: "Could be chance" },
  { key: "effect", label: "Too small to matter" },
  { key: "leakage", label: "Too perfect to trust" },
  { key: "confirmation", label: "Failed on held-back rows" },
  { key: "stability", label: "Unstable when resampled" },
  { key: "explained", label: "Explained by time or blank zeros" },
];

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
