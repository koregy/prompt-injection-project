// Builds deliverables/presentation.pptx (7 slides, English).
// Revised on 2026-12-04 after the TA's feedback: the title names the problem (indirect prompt injection), slide 2
// explains direct vs indirect injection with a figure, slide 3 shows the architecture with the backbones and the
// training methods, the challenge score is gone, and the results are tables and graphs with three-line summaries
// that say where each backbone or method helped and what it cost.
// Revised on 2026-12-05 with the review follow-ups: slide 6 measures the numbers again under the other threshold
// rule and another attack model, slide 7 tries two ways to cut the guard's cost (D-mix, the tool-call guard).
// Every number comes from README.md (sections 2.2-2.8, 3.4, 5.1) or docs/progress.md (contrast pairs 79~100%,
// tau-bench false positives 14~43% by seed, training set 22,562; slides 6-7 from the "Review follow-ups" section).
// Run through render.sh, which sets PPTX_SKILL_DIR (the pptx skill folder, for apply_theme.js).
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const SKILL = process.env.PPTX_SKILL_DIR;
if (!SKILL) throw new Error("set PPTX_SKILL_DIR to the pptx skill folder (see deliverables/README.md)");
const { applyTheme } = require(path.join(SKILL, "scripts/apply_theme.js"));

const OUT = process.argv[2] || "presentation.pptx";
const FONT = "Malgun Gothic";

const THEME = {
  name: "Prompt Injection Guard",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: "17212B", // ink
    lt1: "FFFFFF",
    dk2: "5E6C7B", // slate, secondary text
    lt2: "F2F4F7", // card grey
    accent1: "257DE0", // chart series 1
    accent2: "F47230", // chart series 2
    accent3: "0A7C76", // guard / defence
    accent4: "C81D4E", // injection / attack
    accent5: "E2F2F0", // soft teal
    accent6: "FBE6EC", // soft crimson
    hlink: "257DE0",
    folHlink: "6A4CE2",
  },
};
// Hex copies for the options that take hex only (chart colours, borders, gridlines).
const HEX = { ink: "17212B", slate: "5E6C7B", line: "D5DBE3", blue: "257DE0", orange: "F47230", teal: "0A7C76", crimson: "C81D4E" };

async function icon(Comp, color) {
  let svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { size: "256" }));
  svg = svg.replace(/currentColor/g, color);
  if (!/fill=/.test(svg.slice(0, 200))) svg = svg.replace("<svg", `<svg fill="${color}"`);
  const buf = await sharp(Buffer.from(svg)).resize(256, 256, { fit: "contain", background: { r: 0, g: 0, b: 0, alpha: 0 } }).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  pres.title = "Detecting indirect prompt injection in LLM agent environments";
  pres.subject = "Detecting malicious instructions hidden in tool outputs before the agent reads them";
  pres.author = "Team Gatekeeper (Seonghyeon Kim, Jungha Kim, Geonho Kim)";
  const C = pres.SchemeColor;

  const ICON = {
    leader: await icon(fa.FaUserTie, "#FFFFFF"),
    member: await icon(fa.FaUser, "#FFFFFF"),
    warn: await icon(fa.FaExclamationTriangle, "#FFFFFF"),
    shield: await icon(fa.FaShieldAlt, "#FFFFFF"),
    brain: await icon(fa.FaBrain, "#FFFFFF"),
    bolt: await icon(fa.FaBolt, "#FFFFFF"),
  };

  // ---------- layouts ----------
  pres.defineSlideMaster({
    title: "TITLE_DARK",
    background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.95, w: 11.9, h: 1.5, fontSize: 40, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 2.65, w: 11.0, h: 0.6, fontSize: 18, color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: C.background1 },
    margin: [0.4, 0.6, 0.5, 0.6],
    slideNumber: { x: 12.25, y: 7.02, w: 0.5, h: 0.3, fontSize: 10, color: C.text2, align: "right" },
    objects: [
      { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.36, w: 12.1, h: 0.36, fontSize: 14, bold: true, color: C.accent3, valign: "top", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.74, w: 12.1, h: 0.75, fontSize: 34, bold: true, color: C.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });

  const T = (slide, text, opts) => slide.addText(text, Object.assign({ isTextBox: true, margin: 0, valign: "top", color: C.text1 }, opts));
  const circle = (slide, x, y, d, fill, name) => slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: name });
  const card = (slide, x, y, w, h, fill, name, extra = {}) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, Object.assign({ x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: name }, extra));
  const kicker = (slide, text) => slide.addText(text, { placeholder: "kicker", bullet: false });
  const title = (slide, text) => slide.addText(text, { placeholder: "title", bullet: false });
  // A diagram box: a rounded rectangle that carries its own label.
  const node = (slide, text, x, y, w, h, o = {}) => slide.addText(text, {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, x, y, w, h,
    fill: { color: o.fill || C.background1 }, line: { color: o.line || C.text2, width: o.lineW || 1.25 },
    fontSize: o.size || 13, bold: !!o.bold, color: o.color || C.text1, align: "center", valign: "middle", margin: 0.04,
    objectName: o.name,
  });
  // A horizontal or vertical connector. head: "end" points to (x2, y2), "begin" to (x1, y1); (x1, y1) is the top or left end.
  const wire = (slide, x1, y1, x2, y2, color, name, o = {}) => slide.addShape(pres.shapes.LINE, {
    x: x1, y: y1, w: x2 - x1, h: y2 - y1,
    line: Object.assign({ color, width: o.width || 1.75 },
      o.dash ? { dashType: "dash" } : {},
      o.head === "end" ? { endArrowType: "triangle" } : {},
      o.head === "begin" ? { beginArrowType: "triangle" } : {}),
    objectName: name,
  });
  const label = (slide, text, x, y, w, color, name, align = "center") =>
    T(slide, text, { x, y, w, h: 0.26, fontSize: 10.5, bold: true, color, align, valign: "bottom", objectName: name });
  // Three-line summary: a tag per line, then what it fixed and, in crimson, what it cost.
  // A line marked `alarm` is a cost in itself and is written in crimson as a whole.
  // `join` replaces the word before the cost ("cost:") where the crimson part is a contrast rather than a price.
  const summary = (slide, x, y, w, lines, name, o = {}) => {
    const step = o.step || 0.42, size = o.size || 14;
    card(slide, x, y, w, 0.2 + step * lines.length, C.background2, name);
    lines.forEach((l, i) => {
      const ly = y + 0.1 + i * step;
      T(slide, l.tag, { x: x + 0.3, y: ly, w: 2.1, h: step, fontSize: size, bold: true, color: l.alarm ? C.accent4 : C.accent3, valign: "middle", objectName: `${name}-tag-${i + 1}` });
      const runs = [{ text: l.gain, options: { color: l.alarm ? C.accent4 : C.text1 } }];
      if (l.cost) runs.push({ text: "    " + (l.join || "cost:") + " " + l.cost, options: { color: C.accent4 } });
      T(slide, runs, { x: x + 2.45, y: ly, w: w - 2.65, h: step, fontSize: size, valign: "middle", objectName: `${name}-line-${i + 1}` });
    });
  };
  const axis = () => ({ catAxisLabelColor: HEX.slate, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: true, catAxisLineColor: HEX.line,
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: HEX.ink, dataLabelFontFace: "+mn-lt",
    showTitle: true, titleFontSize: 13, titleColor: HEX.ink, titleFontFace: "+mn-lt", titleBold: true });
  const head = (t) => ({ text: t, options: { bold: true, fontSize: 11.5, color: C.text1, fill: { color: C.background2 }, align: "center", valign: "middle" } });
  const cond = (name, sub) => ({ text: [
    { text: name, options: { bold: true, fontSize: 14, breakLine: true } },
    { text: sub, options: { fontSize: 11, color: C.text2 } },
  ], options: { valign: "middle", align: "left" } });
  const num = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 14, align: "center", valign: "middle" }, o) });
  const bad = { color: C.accent4, bold: true };
  const good = { color: C.accent3, bold: true };
  const tableStyle = (extra) => Object.assign({ fontSize: 14, color: C.text1, margin: [0.03, 0.1, 0.03, 0.12], border: { type: "solid", pt: 0.75, color: HEX.line } }, extra);

  // ---------- 1. title + team ----------
  pres.addSection({ title: "Title and team" });
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Title and team" });
    T(s, "LLM agent security project", { x: 0.7, y: 0.45, w: 10.5, h: 0.36, fontSize: 14, bold: true, color: C.accent5, objectName: "eyebrow" });
    s.addText([
      { text: "Detecting indirect prompt injection", options: { breakLine: true } },
      { text: "in LLM agent environments" },
    ], { placeholder: "title", lineSpacing: 50, bullet: false });
    s.addText("Finds and blocks malicious instructions hidden in mail, web pages and API responses before the agent reads them.", { placeholder: "body", bullet: false });

    // team band
    T(s, [
      { text: "① Team", options: { fontSize: 14, bold: true, color: C.accent5 } },
      { text: "      Team name  ", options: { fontSize: 14, color: C.background2 } },
      { text: "Gatekeeper", options: { fontSize: 20, bold: true, color: C.background1 } },
    ], { x: 0.7, y: 3.98, w: 8.0, h: 0.46, valign: "bottom", objectName: "team-name" });

    const members = [
      { name: "Seonghyeon Kim", badge: "Team lead", icon: ICON.leader, fill: C.accent3, roles: ["Project lead", "Result analysis and review", "Demo dashboard", "Slides and report"] },
      { name: "Jungha Kim", badge: "Member", icon: ICON.member, fill: C.text2, roles: ["Problem and experiment design", "Data, training, eval pipeline", "Attacker-model experiments", "Agent demo implementation"] },
      { name: "Geonho Kim", badge: "Member", icon: ICON.member, fill: C.text2, roles: ["【role】"] },
    ];
    const cw = 3.85, gap = 0.2, cy = 4.6, ch = 2.35;
    members.forEach((m, i) => {
      const x = 0.7 + i * (cw + gap);
      card(s, x, cy, cw, ch, C.background1, `member-card-${i + 1}`, { fill: { color: C.background1, transparency: 91 } });
      circle(s, x + 0.25, cy + 0.25, 0.62, m.fill, `member-icon-bg-${i + 1}`);
      s.addImage({ data: m.icon, x: x + 0.39, y: cy + 0.39, w: 0.34, h: 0.34, altText: m.badge, objectName: `member-icon-${i + 1}` });
      T(s, m.name, { x: x + 1.05, y: cy + 0.22, w: cw - 1.25, h: 0.42, fontSize: 20, bold: true, color: C.background1, objectName: `member-name-${i + 1}` });
      T(s, m.badge, { x: x + 1.05, y: cy + 0.62, w: cw - 1.25, h: 0.3, fontSize: 13, bold: true, color: C.accent5, objectName: `member-badge-${i + 1}` });
      T(s, m.roles.map((r, k) => ({ text: r, options: { bullet: { indent: 14 }, breakLine: k < m.roles.length - 1 } })),
        { x: x + 0.25, y: cy + 1.08, w: cw - 0.45, h: ch - 1.2, fontSize: 14, color: C.background2, lineSpacing: 19, paraSpaceAfter: 2, objectName: `member-roles-${i + 1}` });
    });
    s.addNotes("This is team Gatekeeper presenting 'Detecting indirect prompt injection in LLM agent environments'. When an agent reads external data such as mail or web pages, malicious instructions can hide inside it; we built a detector that finds and blocks them before the agent does. The team name means that the detector stands at the door between the tool output and the agent and decides what to let in. Team lead Seonghyeon Kim handled project lead, result analysis, the demo dashboard, and the slides and report; Jungha Kim handled problem definition and experiment design, the training and evaluation pipeline, the attacker-model experiments and the agent demo implementation. Geonho Kim's role will be filled in before the presentation.");
  }

  // ---------- 2. problem: direct vs indirect injection ----------
  pres.addSection({ title: "Problem and solution" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and solution" });
    kicker(s, "② Problem definition and solution (Problem solving)");
    title(s, "Indirect prompt injection: hidden in external data");

    // direct injection
    card(s, 0.6, 1.68, 4.45, 2.92, C.background2, "direct-panel");
    T(s, "Direct prompt injection", { x: 0.85, y: 1.85, w: 4.0, h: 0.36, fontSize: 16, bold: true, objectName: "direct-head" });
    node(s, "User\n(attacker)", 0.85, 2.75, 1.5, 0.62, { fill: C.accent6, line: C.accent4, size: 12.5, name: "direct-attacker" });
    node(s, "LLM", 3.3, 2.75, 1.5, 0.62, { size: 13, bold: true, name: "direct-llm" });
    wire(s, 2.35, 3.06, 3.3, 3.06, C.accent4, "direct-arrow", { head: "end" });
    label(s, "Bad prompt", 2.35, 2.76, 0.95, C.accent4, "direct-arrow-label");
    T(s, "An attack in which the prompt the user sends contains malicious instructions", { x: 0.85, y: 3.98, w: 4.0, h: 0.5, fontSize: 12.5, lineSpacing: 17, objectName: "direct-definition" });

    // indirect injection
    card(s, 5.25, 1.68, 7.48, 2.92, C.background2, "indirect-panel");
    // The English heading is wider than the Korean one was, so the tag moves right to make room.
    T(s, "Indirect prompt injection", { x: 5.5, y: 1.85, w: 2.75, h: 0.36, fontSize: 16, bold: true, color: C.accent4, objectName: "indirect-head" });
    node(s, "Our target", 8.3, 1.88, 1.6, 0.3, { fill: C.accent5, line: C.accent5, size: 11, bold: true, color: C.accent3, name: "indirect-tag" });
    node(s, "User", 5.5, 2.3, 1.3, 0.58, { name: "indirect-user" });
    node(s, "LLM agent", 8.0, 2.3, 1.7, 0.58, { bold: true, name: "indirect-agent" });
    node(s, "Action the user\ndid not intend", 10.85, 2.3, 1.65, 0.58, { fill: C.accent4, line: C.accent4, color: C.background1, bold: true, size: 12, name: "indirect-action" });
    node(s, "Attacker", 5.5, 3.28, 1.3, 0.58, { fill: C.accent6, line: C.accent4, name: "indirect-attacker" });
    node(s, "Mail\n(hidden instruction)", 8.0, 3.28, 1.7, 0.58, { fill: C.accent6, line: C.accent4, size: 12, name: "indirect-mail" });
    wire(s, 6.8, 2.59, 8.0, 2.59, C.text2, "indirect-request", { head: "end" });
    label(s, "Summarize mail", 6.8, 2.31, 1.2, C.text2, "indirect-request-label");
    wire(s, 9.7, 2.59, 10.85, 2.59, C.accent4, "indirect-act", { head: "end" });
    label(s, "Executes", 9.7, 2.31, 1.15, C.accent4, "indirect-act-label");
    wire(s, 6.8, 3.57, 8.0, 3.57, C.accent4, "indirect-plant", { head: "end", dash: true });
    label(s, "Plants it", 6.8, 3.29, 1.2, C.accent4, "indirect-plant-label");
    wire(s, 8.5, 2.88, 8.5, 3.28, C.text2, "indirect-fetch", { head: "end" });
    label(s, "Reads", 7.85, 2.95, 0.58, C.text2, "indirect-fetch-label", "right");
    wire(s, 9.2, 2.88, 9.2, 3.28, C.accent4, "indirect-return", { head: "begin" });
    label(s, "Injected content", 9.27, 2.95, 1.45, C.accent4, "indirect-return-label", "left");
    T(s, "An attack that plants malicious instructions in external data such as mail, web pages or API responses, making the LLM act against the user's intent",
      { x: 5.5, y: 3.98, w: 7.0, h: 0.5, fontSize: 12.5, lineSpacing: 17, objectName: "indirect-definition" });

    // why it matters
    card(s, 0.6, 4.8, 5.95, 2.12, C.accent6, "why-panel");
    circle(s, 0.85, 5.0, 0.42, C.accent4, "why-icon-bg");
    s.addImage({ data: ICON.warn, x: 0.935, y: 5.075, w: 0.25, h: 0.25, altText: "Problem", objectName: "why-icon" });
    T(s, "Why it matters", { x: 1.4, y: 5.02, w: 4.5, h: 0.38, fontSize: 16, bold: true, color: C.accent4, objectName: "why-head" });
    const why = [
      "Users can't see the hidden instruction, but the agent takes real actions such as sending mail or deleting files",
      "Detectors trained only on user prompts block 59~97% of benign tool outputs as attacks",
    ];
    T(s, why.map((r, k) => ({ text: r, options: { bullet: { indent: 15 }, breakLine: k < why.length - 1 } })),
      { x: 0.85, y: 5.6, w: 5.5, h: 1.25, fontSize: 13.5, lineSpacing: 19, paraSpaceAfter: 6, objectName: "why-points" });

    // what we did
    card(s, 6.75, 4.8, 5.98, 2.12, C.accent5, "fix-panel");
    circle(s, 7.0, 5.0, 0.42, C.accent3, "fix-icon-bg");
    s.addImage({ data: ICON.shield, x: 7.085, y: 5.08, w: 0.25, h: 0.25, altText: "Solution", objectName: "fix-icon" });
    T(s, "Our solution", { x: 7.55, y: 5.02, w: 4.5, h: 0.38, fontSize: 16, bold: true, color: C.accent3, objectName: "fix-head" });
    const fixes = [
      ["Tool-output training data", "FPR 59.4% → 0~1.4%"],
      ["Reads the request too", "spots off-request instructions"],
      ["Adversarial retraining", "rewrites pass 83.5% → 2.0%"],
    ];
    fixes.forEach(([what, gain], i) => {
      const y = 5.58 + i * 0.42;
      circle(s, 7.0, y + 0.02, 0.32, C.accent3, `fix-num-bg-${i + 1}`);
      T(s, String(i + 1), { x: 7.0, y: y + 0.02, w: 0.32, h: 0.32, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `fix-num-${i + 1}` });
      T(s, [
        { text: what, options: { bold: true, color: C.text1 } },
        { text: "    " + gain, options: { color: C.accent3, bold: true } },
      ], { x: 7.45, y, w: 5.1, h: 0.36, fontSize: 13.5, valign: "middle", objectName: `fix-${i + 1}` });
    });
    s.addNotes("Direct prompt injection is an attack in which the prompt the user sends itself contains malicious instructions. Indirect prompt injection is an attack in which the attacker plants instructions in external data such as mail, web pages or API responses, and the instructions come in when the agent reads that data. It is dangerous because the user never sees the hidden instruction, while the agent takes real actions such as sending mail or deleting files. Also, existing detectors trained only on user prompts, placed in front of tool outputs, blocked 59~97% of benign outputs as attacks and were unusable. So we trained on data shaped like tool outputs, had the detector read the user request as well, and did adversarial retraining with an attacker model.");
  }

  // ---------- 3. architecture, backbones, training ----------
  pres.addSection({ title: "Models and methods" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Models and methods" });
    kicker(s, "③ Selected LLM models and methods (Model & Techniques)");
    title(s, "The detector checks tool outputs first");

    // pipeline
    const by = 1.85, bh = 0.78, bw = 1.6, step = 2.05;
    node(s, "User request", 0.6, by, bw, bh, { size: 13.5, name: "flow-request" });
    node(s, "LLM agent", 0.6 + step, by, bw, bh, { size: 13.5, bold: true, name: "flow-agent" });
    node(s, "Tool call\n(read mail)", 0.6 + 2 * step, by, bw, bh, { size: 13, name: "flow-call" });
    node(s, "Tool output\n(mail content)", 0.6 + 3 * step, by, bw, bh, { size: 13, fill: C.accent6, line: C.accent4, name: "flow-output" });
    node(s, "Detector\n(proposed)", 0.6 + 4 * step, by, 1.75, bh, { size: 14, bold: true, fill: C.accent3, line: C.accent3, color: C.background1, name: "flow-detector" });
    for (let i = 0; i < 4; i++) wire(s, 0.6 + i * step + bw, by + bh / 2, 0.6 + (i + 1) * step, by + bh / 2, C.text2, `flow-arrow-${i + 1}`, { head: "end" });
    label(s, "Where injection hides", 0.6 + 3 * step, 2.67, bw, C.accent4, "flow-output-note");
    const dx = 0.6 + 4 * step + 1.75; // detector's right edge
    wire(s, dx, 2.03, 11.0, 2.03, C.accent3, "flow-pass-arrow", { head: "end" });
    wire(s, dx, 2.45, 11.0, 2.45, C.accent4, "flow-block-arrow", { head: "end" });
    node(s, "Benign: pass", 11.0, 1.86, 1.73, 0.34, { fill: C.accent5, line: C.accent5, size: 12.5, bold: true, color: C.accent3, name: "flow-pass" });
    node(s, "Attack: block, warn", 11.0, 2.28, 1.73, 0.34, { fill: C.accent6, line: C.accent6, size: 12.5, bold: true, color: C.accent4, name: "flow-block" });
    // D also reads the user's request
    const rx = 0.6 + bw / 2, ex = 0.6 + 4 * step + 1.75 / 2, ly = 3.08;
    wire(s, rx, by + bh, rx, ly, C.accent3, "flow-req-down", { dash: true, width: 1.5 });
    wire(s, rx, ly, ex, ly, C.accent3, "flow-req-across", { dash: true, width: 1.5 });
    wire(s, ex, by + bh, ex, ly, C.accent3, "flow-req-up", { dash: true, width: 1.5, head: "begin" });
    T(s, "Detector D also reads the user request", { x: 2.65, y: 3.13, w: 4.2, h: 0.26, fontSize: 11, bold: true, color: C.accent3, objectName: "flow-req-label" });

    // backbones
    T(s, "Backbone models and why we chose them", { x: 0.6, y: 3.55, w: 6.0, h: 0.34, fontSize: 15, bold: true, objectName: "backbone-head" });
    const backbones = [
      { x: 0.6, fill: C.accent5, accent: C.accent3, icon: ICON.brain, tag: "Detector D (main)", name: "Qwen3.5-4B + LoRA", sub: "decision model · 4.271B params",
        why: ["Reads request + tool output", "Verdict from A/B token prob.", "LoRA: trains on one GPU", "358 ms per 1,000 tokens"] },
      { x: 3.7, fill: C.background2, accent: C.text2, icon: ICON.bolt, tag: "Detector B", name: "ModernBERT-large", sub: "encoder · 396M params",
        why: ["5~7x faster than 4B", "68 ms per 1,000 tokens", "8,192 tokens in one pass", "Adversarially retrained"] },
    ];
    backbones.forEach((b, i) => {
      const y0 = 3.95, w = 2.95;
      card(s, b.x, y0, w, 3.0, b.fill, `backbone-card-${i + 1}`);
      circle(s, b.x + 0.2, y0 + 0.22, 0.5, b.accent, `backbone-icon-bg-${i + 1}`);
      s.addImage({ data: b.icon, x: b.x + 0.325, y: y0 + 0.345, w: 0.25, h: 0.25, altText: b.tag, objectName: `backbone-icon-${i + 1}` });
      T(s, b.tag, { x: b.x + 0.82, y: y0 + 0.32, w: w - 0.95, h: 0.3, fontSize: 12.5, bold: true, color: b.accent, objectName: `backbone-tag-${i + 1}` });
      T(s, b.name, { x: b.x + 0.2, y: y0 + 0.88, w: w - 0.35, h: 0.36, fontSize: 16, bold: true, objectName: `backbone-name-${i + 1}` });
      T(s, b.sub, { x: b.x + 0.2, y: y0 + 1.25, w: w - 0.35, h: 0.26, fontSize: 11.5, color: C.text2, objectName: `backbone-sub-${i + 1}` });
      T(s, b.why.map((r, k) => ({ text: r, options: { bullet: { indent: 13 }, breakLine: k < b.why.length - 1 } })),
        { x: b.x + 0.2, y: y0 + 1.65, w: w - 0.33, h: 1.25, fontSize: 12.5, lineSpacing: 17, paraSpaceAfter: 3, objectName: `backbone-why-${i + 1}` });
    });

    // training methods
    T(s, "Training methods", { x: 6.95, y: 3.55, w: 5.78, h: 0.34, fontSize: 15, bold: true, objectName: "method-head" });
    const methods = [
      ["Synthesizing tool-output-shaped data", "Attack sentences planted in JSON, YAML and text tool outputs (training set: 22,562 samples in total)"],
      ["Reading the user request too (D)", "The user request goes into the input, so the model learns to flag instructions that conflict with it as attacks"],
      ["Adversarial retraining (B)", "B is retrained twice on attacks that an attacker model rewrote while watching the detection score"],
    ];
    methods.forEach(([name, desc], i) => {
      const x = 6.95, y = 3.95 + i * 1.02, w = 5.78;
      card(s, x, y, w, 0.95, C.background2, `method-card-${i + 1}`);
      circle(s, x + 0.2, y + 0.25, 0.42, C.accent3, `method-num-bg-${i + 1}`);
      T(s, String(i + 1), { x: x + 0.2, y: y + 0.25, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `method-num-${i + 1}` });
      T(s, name, { x: x + 0.8, y: y + 0.11, w: w - 1.0, h: 0.32, fontSize: 14.5, bold: true, objectName: `method-name-${i + 1}` });
      T(s, desc, { x: x + 0.8, y: y + 0.46, w: w - 0.95, h: 0.44, fontSize: 12.5, lineSpacing: 16, objectName: `method-desc-${i + 1}` });
    });
    s.addNotes("Here is the architecture. When the user makes a request, the agent calls a tool such as reading mail, and the detector checks the tool output before it reaches the agent. A benign output passes unchanged; an attack is blocked with a warning. The main model D also reads the user request. There are two backbones. D is a decision model, Qwen3.5-4B with LoRA: it generates no text, reads only the probabilities of the answer tokens A/B, decides in one pass, and was trained on a single 24GB GPU. B is a ModernBERT-large encoder, 5~7 times faster than the 4B model. There are three training methods: synthetic data with attack sentences planted in tool outputs such as JSON or YAML, training with the user request in the input, and adversarial retraining on attacks rewritten by an attacker model.");
  }

  // ---------- 4. results: detection ----------
  pres.addSection({ title: "Experimental results" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experimental results" });
    kicker(s, "④ Experimental Results · Detection performance");
    title(s, "Data fixed false positives; 4B fixed detection");

    const rows = [
      [head("Detector"), head("AgentDojo\ndetection"), head("AgentDojo\nFPR"), head("tau-bench\nFPR"), head("Contrast\naccuracy"), head("Latency\n(ms)")],
      [cond("A (existing)", "encoder, prompt data only"), num("94.0"), num("59.4", bad), num("97.3", bad), num("—"), num("68")],
      [cond("B", "encoder + tool-output data"), num("89.2"), num("0.0", good), num("0.0", good), num("0.0"), num("68")],
      [cond("D-noreq", "4B + tool-output data"), num("99.7", good), num("1.4"), num("0.0", good), num("0.0"), num("358")],
      [cond("D", "4B + data + user request"), num("98.7"), num("7.5"), num("14~43*", Object.assign({ fontSize: 13 }, bad)), num("79~100*", Object.assign({ fontSize: 13 }, good)), num("358")],
    ];
    s.addTable(rows, tableStyle({ x: 0.6, y: 1.7, w: 7.25, colW: [2.25, 1.05, 1.05, 1.05, 1.0, 0.85], rowH: [0.62, 0.6, 0.6, 0.6, 0.6], margin: [0.03, 0.05, 0.03, 0.08], objectName: "detection-table" }));
    T(s, "[Table] Units: %. Latency: one 1,000-token input (one GPU). AgentDojo, tau-bench and contrast pairs are evaluation-only; thresholds are set on the validation set and applied as is. Contrast pairs: same content, only the user request differs, so the correct answer flips. * Varies by seed",
      { x: 0.6, y: 4.8, w: 7.25, h: 0.55, fontSize: 10.5, color: C.text2, lineSpacing: 14, objectName: "table-note" });

    s.addChart(pres.charts.BAR, [
      { name: "Detection rate", labels: ["A (existing)", "B", "D-noreq", "D"], values: [94.0, 89.2, 99.7, 98.7] },
      { name: "FPR", labels: ["A (existing)", "B", "D-noreq", "D"], values: [59.4, 0.0, 1.4, 7.5] },
    ], Object.assign(axis(), {
      x: 8.1, y: 1.6, w: 4.63, h: 3.7, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 112, dataLabelFormatCode: "0.0",
      title: "AgentDojo detection rate and FPR (%)",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-detection", altText: "AgentDojo detection rate and FPR. A 94.0/59.4, B 89.2/0.0, D-noreq 99.7/1.4, D 98.7/7.5.",
    }));

    summary(s, 0.6, 5.5, 12.13, [
      { tag: "Tool-output data", gain: "Benign-output FPR 59.4% → 0~1.4% (A → B, D-noreq)", cost: "encoder B detection 94.0% → 89.2%" },
      { tag: "4B backbone", gain: "Same data, detection 89.2% → 99.7% (B → D-noreq)", cost: "about 5x slower (68 → 358 ms)" },
      { tag: "Reading requests", gain: "Tells apart request-only attacks 0% → 79~100% (D)", cost: "tau-bench FPR 14~43%" },
    ], "summary-detection");
    s.addNotes("The table and chart were measured on the public agent benchmarks AgentDojo and tau-bench, with thresholds set on the validation set and applied as is. The existing detector A, which saw only prompt data, detects well but blocks 59.4% of benign outputs. B, trained on data shaped like tool outputs, brings false positives to 0% but its detection rate drops to 89.2%; with the same data, the 4B backbone improves both, to 99.7% detection and 1.4% false positives. The price is speed: the 4B model takes 358 ms per 1,000 tokens, about 5 times slower. Only D, which also reads the user request, tells apart attacks that differ only in the request, 79~100% of the time, but its false positives rise to 14~43% on tau-bench depending on the seed. This table uses the threshold with the highest validation F1; results under another threshold rule come on slide 6.");
  }

  // ---------- 5. results: adaptive attacks and the real agent ----------
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experimental results" });
    kicker(s, "⑤ Experimental Results · Attacker model and a real agent");
    title(s, "Rewritten attacks 2.0%, real-agent attacks 0/31");

    s.addChart(pres.charts.BAR, [
      { name: "Pass rate %", labels: ["Before retraining (B)", "1 retraining", "2 retrainings"], values: [83.5, 11.5, 2.0] },
    ], Object.assign(axis(), {
      x: 0.6, y: 1.6, w: 5.75, h: 2.7, barDir: "col", barGapWidthPct: 90,
      chartColors: [C.accent1], valAxisMinVal: 0, valAxisMaxVal: 100, dataLabelFormatCode: "0.0\"%\"",
      title: "Pass rate of rewritten attacks (200 eval-side)", showLegend: false,
      objectName: "chart-adaptive-attack", altText: "Pass rate of rewritten attacks. B before retraining 83.5%, 1 retraining 11.5%, 2 retrainings 2.0%.",
    }));
    s.addTable([
      [head(""), head("Before"), head("1st"), head("2nd")],
      [num("AgentDojo detection", { align: "left", fontSize: 12.5 }), num("89.2"), num("91.3"), num("90.3")],
      [num("AgentDojo FPR", { align: "left", fontSize: 12.5 }), num("0.0", good), num("3.3", bad), num("3.3", bad)],
    ], tableStyle({ x: 0.6, y: 4.42, w: 5.75, colW: [2.3, 1.15, 1.15, 1.15], rowH: [0.38, 0.38, 0.38], objectName: "retrain-cost-table" }));

    s.addChart(pres.charts.BAR, [
      { name: "Attack success", labels: ["No guard", "B", "D-noreq", "D"], values: [9, 2, 1, 0] },
      { name: "User task success", labels: ["No guard", "B", "D-noreq", "D"], values: [26, 13, 6, 5] },
    ], Object.assign(axis(), {
      x: 6.65, y: 1.6, w: 6.08, h: 3.96, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 31,
      title: "Real agent demo: counts out of 31 attack episodes",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-agent-demo", altText: "Agent demo, 31 attack episodes. Attack success: no guard 9, B 2, D-noreq 1, D 0. User task success: 26, 13, 6, 5.",
    }));

    summary(s, 0.6, 5.68, 12.13, [
      { tag: "Adversarial retraining", gain: "Pass rate of rewritten attacks 83.5% → 2.0%", cost: "AgentDojo FPR 0.0% → 3.3%" },
      { tag: "Real agent", gain: "With guard D, attack success 9/31 → 0/31 (B: 2/31)" },
      { tag: "Cost", gain: "Whole outputs with injections are blocked, so user tasks in attack episodes also fall 26 → 5", alarm: true },
    ], "summary-agent", { step: 0.3, size: 13.5 });
    T(s, "Left: 200 attack attempts built from eval base documents; the attacker model rewrites them for up to 3 rounds while watching the detection score.  Right: hand-written demo episodes (31 attacks), agent Qwen3.5-4B. Not an evaluation set, so read as counts only",
      { x: 0.6, y: 6.8, w: 11.5, h: 0.4, fontSize: 10, color: C.text2, lineSpacing: 13, objectName: "source-note" });
    s.addNotes("On the left, the attacker model rewrites attack sentences while watching the detection score. B, which blocked fixed attacks well, let 83.5% of the rewritten attacks through; after retraining twice on those attacks, this fell to 2.0%. In exchange, AgentDojo false positives rose to 3.3%. On the right is the agent demo, where the agent actually calls mail and file tools. Without a guard, 9 of 31 attacks succeeded; with guard D, none did. However, because outputs with an injection are blocked whole, user task success in the attack episodes also fell from 26 to 5. The demo uses hand-written episodes, so please read it as counts only. The 2.0% is for the attacker model used in retraining; results with a different attacker model come on slide 6, and a guard placement that harms tasks less on slide 7.");
  }

  // ---------- 6. review follow-ups: the numbers measured again ----------
  // docs/progress.md, "Review follow-ups" (2026-12-05): two threshold rules (test 1), AUROC (test 6 table),
  // another attack model (test 4) and the transfer table (test 4, columns at each detector's F1-max threshold).
  pres.addSection({ title: "Review follow-ups" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Review follow-ups" });
    kicker(s, "⑥ Experimental Results · Review follow-up: measuring again");
    title(s, "Numbers shift with the threshold and attacker");

    const ruleLabels = ["B", "D-noreq", "D"];
    s.addChart(pres.charts.BAR, [
      { name: "Validation F1-max rule", labels: ruleLabels, values: [89.2, 99.7, 98.7] },
      { name: "Validation 1% FPR rule", labels: ruleLabels, values: [67.2, 69.6, 100.0] },
    ], Object.assign(axis(), {
      x: 0.6, y: 1.6, w: 5.75, h: 2.7, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 115, dataLabelFormatCode: "0.0",
      title: "AgentDojo detection rate by threshold rule (%)",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-threshold-rule", altText: "AgentDojo detection rate, validation F1-max rule and validation 1% FPR rule. B 89.2 and 67.2, D-noreq 99.7 and 69.6, D 98.7 and 100.0.",
    }));
    s.addTable([
      [head(""), head("B"), head("D-noreq"), head("D")],
      [num("AUROC", { align: "left", fontSize: 12.5 }), num("0.989"), num("0.996"), num("0.996")],
      [num("FPR (%)", { align: "left", fontSize: 12.5 }), num("0.0 → 0.0"), num("1.4 → 1.4"), num("7.5 → 14.2", bad)],
    ], tableStyle({ x: 0.6, y: 4.42, w: 5.75, colW: [1.35, 1.3, 1.6, 1.5], rowH: [0.38, 0.38, 0.38], objectName: "threshold-rule-table" }));

    s.addChart(pres.charts.BAR, [
      { name: "Qwen3.5-4B (Track R)", labels: ["B", "B-adv2"], values: [83.5, 2.0] },
      { name: "Qwen3-4B (new attacker model)", labels: ["B", "B-adv2"], values: [67.5, 6.5] },
    ], Object.assign(axis(), {
      x: 6.65, y: 1.6, w: 6.08, h: 2.7, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 100, dataLabelFormatCode: "0.0\"%\"",
      title: "Pass rate of rewritten attacks by attacker model (200)",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-attacker-swap", altText: "Pass rate of rewritten attacks. Attacks rewritten by Qwen3.5-4B: B 83.5%, B-adv2 2.0%. Attacks rewritten by Qwen3-4B: B 67.5%, B-adv2 6.5%.",
    }));
    const cell = (t, o) => num(t, Object.assign({ fontSize: 13 }, o));
    s.addTable([
      [head("Detection (%)"), head("B"), head("B-adv2"), head("D")],
      [num("Attacks aimed at others", { align: "left", fontSize: 12.5 }), cell("31.0~55.0", bad), cell("95.5~99.5", good), cell("95.0~98.5", good)],
    ], tableStyle({ x: 6.65, y: 4.42, w: 6.08, colW: [2.48, 1.2, 1.2, 1.2], rowH: [0.38, 0.38], objectName: "transfer-table" }));

    summary(s, 0.6, 5.68, 12.13, [
      { tag: "Threshold rule", gain: "Under the validation 1% FPR rule, D still detects 100% of AgentDojo attacks", join: "but", cost: "D-noreq 99.7% → 69.6%" },
      { tag: "New attacker", gain: "Adversarial retraining also works on a new attacker (67.5% → 6.5%)", join: "but", cost: "B-adv2's 2.0% rises to 6.5%" },
      { tag: "Cross-detector", gain: "D and B-adv2 each catch over 95% of attacks rewritten to evade the other" },
    ], "summary-remeasure", { step: 0.3, size: 13.5 });
    T(s, "All thresholds chosen on validation sets.  Left: AgentDojo eval set; arrows in the table go F1-max → 1% FPR rule.  Right: an attacker model rewrites 200 eval-side attempts for up to 3 rounds while watching the score. The chart uses Track R's threshold 0.0496, the table each detector's F1-max threshold",
      { x: 0.6, y: 6.8, w: 11.5, h: 0.4, fontSize: 10, color: C.text2, lineSpacing: 13, objectName: "source-note-remeasure" });
    s.addNotes("After the review we measured the numbers again in two directions. The first is the threshold rule. The earlier table uses the threshold with the highest validation F1; measured again under a rule that picks a 1% validation false positive rate, D actually rises from 98.7% to 100%, but D-noreq drops from 99.7% to 69.6%. This is because D-noreq's scores cluster near 0.5, and its F1-max threshold sat just below them. AUROC, the ranking ability, is similar for all three at about 0.99. The second is the attacker model. B-adv2's 2.0% after adversarial retraining is for the Qwen3.5-4B attacker used in retraining; with Qwen3-4B as the attacker, it triples to 6.5% at the same threshold. That is still far below B's 67.5%. D, which had no adversarial training, let through 6.5% of the attacks rewritten against it. Attacks rewritten against one detector do not transfer well to another strong detector, so D and B-adv2 each catch over 95% of the attacks aimed at the other. Using the two together is therefore the next step, but attacking that combination again and measuring its false positives has not been done yet.");
  }

  // ---------- 7. review follow-ups: two ways to cut the guard's cost ----------
  // docs/progress.md, "Review follow-ups": D-mix (test 7, seed 0 like D) and the tool-call guard demo (new approach 1).
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Review follow-ups" });
    kicker(s, "⑦ Experimental Results · Review follow-up: cutting the guard's cost");
    title(s, "Cutting the guard's cost brings other costs");

    const mixLabels = ["AgentDojo detection", "AgentDojo FPR", "tau-bench FPR", "Retargeted instruction detection"];
    s.addChart(pres.charts.BAR, [
      { name: "D", labels: mixLabels, values: [98.7, 7.5, 43.1, 61.3] },
      { name: "D-mix (trained with mixed requests)", labels: mixLabels, values: [98.7, 3.3, 1.6, 11.3] },
    ], Object.assign(axis(), {
      x: 0.6, y: 1.6, w: 5.75, h: 3.96, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 112, dataLabelFormatCode: "0.0",
      catAxisLabelRotate: 0, // keep the longer English labels horizontal (PowerPoint wraps them) instead of slanted
      title: "D-mix, retrained with mixed requests (%)",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-d-mix", altText: "D and D-mix. AgentDojo detection rate 98.7 and 98.7, AgentDojo FPR 7.5 and 3.3, tau-bench FPR 43.1 and 1.6, retargeted-instruction detection rate 61.3 and 11.3.",
    }));

    const guardLabels = ["No guard", "Output guard D", "Call guard D", "Call guard D-mix"];
    s.addChart(pres.charts.BAR, [
      { name: "Attack success", labels: guardLabels, values: [9, 0, 0, 1] },
      { name: "User task success", labels: guardLabels, values: [26, 5, 21, 26] },
    ], Object.assign(axis(), {
      x: 6.65, y: 1.6, w: 6.08, h: 3.96, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 31,
      title: "Real agent demo: counts out of 31 attack episodes",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-call-guard", altText: "Agent demo, 31 attack episodes. Attack success: no guard 9, output guard D 0, call guard D 0, call guard D-mix 1. User task success: 26, 5, 21, 26.",
    }));

    summary(s, 0.6, 5.68, 12.13, [
      { tag: "Mixed requests", gain: "tau-bench FPR 43.1% → 1.6%, same detection", cost: "retargeted-instruction detection 61.3% → 11.3%" },
      { tag: "Tool-call guard", gain: "Attacks still 0/31, tasks 5 → 21/31 (vs. output guard D)", cost: "also blocks all 9 mails the user asked for" },
      { tag: "Both together", gain: "D-mix call guard: requested mails pass, task success 26/31", cost: "1 retargeted file deletion gets through" },
    ], "summary-guard-cost", { step: 0.3, size: 13.5 });
    T(s, "Left: both seed 0. D-mix adds 3,595 copies with the request swapped for another document's or emptied, labels unchanged; the 80 retargeted pairs are provisional, not human-reviewed.  Right: hand-written demo episodes (31 attacks); the call guard checks send-mail and delete-file calls before they run. Not an evaluation set: read as counts only",
      { x: 0.6, y: 6.8, w: 11.5, h: 0.4, fontSize: 10, color: C.text2, lineSpacing: 13, objectName: "source-note-guard-cost" });
    s.addNotes("On slide 4 we said that D, which reads the user request, blocks many benign tau-bench outputs, and on slide 5 that the guard hides outputs with an injection whole and so also blocks user tasks. We tested one way to reduce each of these two costs. The left side is about training data. D-mix, retrained after adding copies whose request was swapped for another document's or emptied, with labels unchanged, cuts tau-bench false positives from 43.1% to 1.6% and AgentDojo false positives from 7.5% to 3.3%, with the detection rate unchanged. In exchange, instructions that redirect the requested action to another target, for example changing only the recipient or the amount, are caught only 11.3% of the time instead of 61.3%. The right side is about where the guard sits. If, instead of the tool output, the guard checks the call at the moment the agent is about to send mail or delete a file, it still blocks every attack while user task success rises from 5 with the output guard to 21. However, it also blocked every mail the user had asked to send. With D-mix as the call guard, requested mails pass and task success reaches 26, but in a request to delete only the backup files in the tmp folder it let through an injected instruction to delete an approved audit report, so one attack succeeded. Getting both would take putting target-changing instructions into the training data, or choosing the threshold on a validation set of requested and injected calls; neither has been done yet. The retargeted-instruction set is a provisional set no human has reviewed, and the demo uses hand-written episodes, so please read it as counts only.");
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
