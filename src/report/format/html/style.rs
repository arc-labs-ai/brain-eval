//! The page's inlined stylesheet.

/// All CSS, inlined. Dark-first with a light `prefers-color-scheme` override;
/// tables scroll inside their own container so the page body never scrolls
/// sideways.
pub const STYLE: &str = r#"<style>
:root{
  --bg:#0f1115; --panel:#171a21; --panel-2:#1d212b; --line:#2a2f3a;
  --fg:#e6e9ef; --muted:#9aa4b2; --accent:#6ea8fe; --accent-dim:#2a3550;
  --ok:#4ade80; --warn:#fbbf24; --bad:#f87171;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --sans:system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
}
@media (prefers-color-scheme:light){
  :root{
    --bg:#f6f7f9; --panel:#ffffff; --panel-2:#f0f2f5; --line:#e2e6ec;
    --fg:#1a1d24; --muted:#5c6675; --accent:#2563eb; --accent-dim:#dbe6ff;
    --ok:#16a34a; --warn:#b45309; --bad:#dc2626;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:var(--sans);
  font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased}
a{color:var(--accent)}
.hdr{background:linear-gradient(180deg,var(--panel-2),var(--panel));border-bottom:1px solid var(--line)}
.hdr-in{max-width:1180px;margin:0 auto;padding:28px 24px 22px}
.eyebrow{font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:600}
h1{margin:6px 0 18px;font-size:26px;font-weight:700;letter-spacing:-.01em}
.meta-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px 26px}
.meta-item{display:flex;flex-direction:column;gap:2px;min-width:0}
.ml{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.mv{font-family:var(--mono);font-size:12.5px;word-break:break-word}
.wrap{max-width:1180px;margin:0 auto;padding:24px}
.warn{background:color-mix(in srgb,var(--warn) 16%,transparent);border:1px solid var(--warn);
  color:var(--fg);padding:12px 14px;border-radius:10px;margin-bottom:20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin-bottom:22px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px 18px;position:relative;overflow:hidden}
.card::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--muted)}
.card.accent::before{background:var(--accent)} .card.ok::before{background:var(--ok)}
.card.bad::before{background:var(--bad)} .card.muted::before{background:var(--muted)}
.card-label{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.card-value{font-size:30px;font-weight:700;margin:6px 0 4px;font-variant-numeric:tabular-nums}
.card.accent .card-value{color:var(--accent)} .card.ok .card-value{color:var(--ok)} .card.bad .card-value{color:var(--bad)}
.card-sub{font-size:12px;color:var(--muted)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:20px}
.panel h2{margin:0 0 14px;font-size:15px;font-weight:650;letter-spacing:.01em}
.count,.dep{color:var(--muted);font-weight:400;font-size:12px}
.dep{font-style:italic}
.note{color:var(--muted);font-size:12.5px;margin:10px 0 0}
.tbl-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:8px 12px;border-bottom:1px solid var(--line);vertical-align:top}
thead th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.06em;
  position:sticky;top:0;background:var(--panel);white-space:nowrap}
tbody th{font-weight:600}
.num{font-family:var(--mono);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
table.kv td{font-variant-numeric:tabular-nums}
.self-row{background:var(--accent-dim)} .self-row th{color:var(--accent)}
.note-cell{color:var(--muted);max-width:360px}
.bar{position:relative;background:var(--panel-2);border-radius:6px;height:20px;min-width:120px;overflow:hidden}
.bar-fill{position:absolute;left:0;top:0;bottom:0;background:var(--accent);opacity:.55}
.bar-label{position:relative;padding:0 8px;font-family:var(--mono);font-size:12px;line-height:20px}
.chip{display:inline-block;padding:1px 9px;border-radius:999px;font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.chip.v-correct{background:color-mix(in srgb,var(--ok) 22%,transparent);color:var(--ok)}
.chip.v-partial{background:color-mix(in srgb,var(--warn) 22%,transparent);color:var(--warn)}
.chip.v-incorrect{background:color-mix(in srgb,var(--bad) 22%,transparent);color:var(--bad)}
/* Not graded is not a failure: muted, so a retrieval-only run does not read
   as a wall of red. */
.chip.v-notjudged{background:color-mix(in srgb,var(--muted) 18%,transparent);color:var(--muted)}
/* A refusal is the loudest thing on the page, because every figure below it is
   bounded by what it says. A caveat that bounds without forbidding is amber, a
   cleared condition is green and quiet. */
.refusal{background:color-mix(in srgb,var(--bad) 13%,transparent);border:1px solid var(--bad);
  border-left:5px solid var(--bad);padding:11px 14px;border-radius:10px;margin-bottom:14px;font-size:13px}
.cleared{background:color-mix(in srgb,var(--ok) 11%,transparent);border:1px solid var(--ok);
  border-left:5px solid var(--ok);padding:11px 14px;border-radius:10px;margin-bottom:14px;font-size:13px}
.tag{display:inline-block;margin-right:9px;padding:1px 8px;border-radius:5px;font-size:10.5px;
  font-weight:700;text-transform:uppercase;letter-spacing:.07em;background:var(--bad);color:var(--bg);
  vertical-align:1px}
.warn .tag{background:var(--warn)}
.card-badge{margin-top:9px}
/* A bounded figure and an unbounded one must be told apart without reading
   either: the basis chip colours how strong the spread is, the row stripe
   repeats it, and a figure with no spread at all is tinted and says so. */
.chip.b-band{background:color-mix(in srgb,var(--ok) 22%,transparent);color:var(--ok)}
.chip.b-range{background:color-mix(in srgb,var(--warn) 22%,transparent);color:var(--warn)}
.chip.b-point{background:color-mix(in srgb,var(--bad) 22%,transparent);color:var(--bad)}
.chip.b-none{background:color-mix(in srgb,var(--bad) 22%,transparent);color:var(--bad)}
.chip.signal{background:var(--accent-dim);color:var(--accent)}
.stab tr.s-band th{box-shadow:inset 3px 0 var(--ok)}
.stab tr.s-range th{box-shadow:inset 3px 0 var(--warn)}
.stab tr.s-point th{box-shadow:inset 3px 0 var(--bad)}
.stab tr.unbounded{background:color-mix(in srgb,var(--bad) 9%,transparent)}
.stab tr.unbounded th{box-shadow:inset 3px 0 var(--bad)}
.stab td.nospread{color:var(--muted)}
.stab .missing{display:block;margin-top:3px;color:var(--bad);font-size:11.5px}
.stab .band{font-family:var(--mono);font-size:11.5px;color:var(--muted);white-space:nowrap}
.stab-cap-head{margin:20px 0 6px;font-size:13px;font-weight:650}
/* A spread sits in a row of its own beneath the figure it bounds, so the
   accuracy figures keep their column. */
tr.cap-stab>td{padding:0 0 10px 18px;border-bottom:1px solid var(--line);background:var(--panel-2)}
tr.cap-stab .stab{font-size:12px}
tr.cap-uncovered th,tr.cap-uncovered td{color:var(--muted)}
table.cap td.ret{font-family:var(--mono);font-size:11.5px;color:var(--muted)}
.ledger td.q,.ledger td.gt,.ledger td.ans,.ledger td.rz{max-width:280px;white-space:pre-wrap;word-break:break-word}
.ledger td.rz{color:var(--muted);font-size:12px}
.ledger tr.v-correct td:first-child{box-shadow:inset 3px 0 var(--ok)}
.ledger tr.v-partial td:first-child{box-shadow:inset 3px 0 var(--warn)}
.ledger tr.v-incorrect td:first-child{box-shadow:inset 3px 0 var(--bad)}
.ftr{max-width:1180px;margin:0 auto;padding:8px 24px 40px;color:var(--muted);font-size:12px}
</style>"#;
