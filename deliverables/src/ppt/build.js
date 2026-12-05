// Builds deliverables/presentation.pptx (7 slides, Korean).
// Revised on 2026-12-04 after the TA's feedback: the title names the problem (indirect prompt injection), slide 2
// explains direct vs indirect injection with a figure, slide 3 shows the architecture with the backbones and the
// training methods, the challenge score is gone, and the results are tables and graphs with three-line summaries
// that say where each backbone or method helped and what it cost.
// Revised on 2026-12-05 with the review follow-ups: slide 6 measures the numbers again under the other threshold
// rule and another attack model, slide 7 tries two ways to cut the guard's cost (D-mix, the tool-call guard).
// Every number comes from README.md (sections 2.2-2.8, 3.4, 5.1) or docs/progress.md (contrast pairs 79~100%,
// tau-bench false positives 14~43% by seed, training set 22,562; slides 6-7 from the "리뷰 후속" section).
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
  pres.title = "LLM 에이전트 환경에서 간접 프롬프트 인젝션 탐지";
  pres.subject = "도구 출력에 숨은 악성 명령을 에이전트가 읽기 전에 탐지";
  pres.author = "팀 문지기 (김성현, 김정하, 김건호)";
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
  // `join` replaces the word before the cost ("대신") where the crimson part is a contrast rather than a price.
  const summary = (slide, x, y, w, lines, name, o = {}) => {
    const step = o.step || 0.42, size = o.size || 14;
    card(slide, x, y, w, 0.2 + step * lines.length, C.background2, name);
    lines.forEach((l, i) => {
      const ly = y + 0.1 + i * step;
      T(slide, l.tag, { x: x + 0.3, y: ly, w: 2.1, h: step, fontSize: size, bold: true, color: l.alarm ? C.accent4 : C.accent3, valign: "middle", objectName: `${name}-tag-${i + 1}` });
      const runs = [{ text: l.gain, options: { color: l.alarm ? C.accent4 : C.text1 } }];
      if (l.cost) runs.push({ text: "    " + (l.join || "대신") + " " + l.cost, options: { color: C.accent4 } });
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
  pres.addSection({ title: "표지와 팀 구성" });
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "표지와 팀 구성" });
    T(s, "LLM 에이전트 보안 프로젝트", { x: 0.7, y: 0.45, w: 10.5, h: 0.36, fontSize: 14, bold: true, color: C.accent5, objectName: "eyebrow" });
    s.addText([
      { text: "LLM 에이전트 환경에서", options: { breakLine: true } },
      { text: "간접 프롬프트 인젝션 탐지" },
    ], { placeholder: "title", lineSpacing: 50, bullet: false });
    s.addText("메일·웹페이지·API 응답에 숨은 악성 명령을, 에이전트가 읽기 전에 찾아 막습니다.", { placeholder: "body", bullet: false });

    // team band
    T(s, [
      { text: "① 팀 구성", options: { fontSize: 14, bold: true, color: C.accent5 } },
      { text: "      팀명  ", options: { fontSize: 14, color: C.background2 } },
      { text: "문지기", options: { fontSize: 20, bold: true, color: C.background1 } },
    ], { x: 0.7, y: 3.98, w: 8.0, h: 0.46, valign: "bottom", objectName: "team-name" });

    const members = [
      { name: "김성현", badge: "팀장", icon: ICON.leader, fill: C.accent3, roles: ["프로젝트 총괄", "결과 분석·검토", "시연 대시보드", "발표 자료·보고서"] },
      { name: "김정하", badge: "팀원", icon: ICON.member, fill: C.text2, roles: ["문제 정의·실험 설계", "데이터·학습·평가 파이프라인", "공격 모델 실험", "에이전트 시연 구현"] },
      { name: "김건호", badge: "팀원", icon: ICON.member, fill: C.text2, roles: ["【역할】"] },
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
    s.addNotes("팀 문지기의 'LLM 에이전트 환경에서 간접 프롬프트 인젝션 탐지'를 발표합니다. 에이전트가 메일이나 웹페이지 같은 외부 데이터를 읽을 때, 그 안에 숨은 악성 명령을 에이전트보다 먼저 찾아 막는 탐지 모델을 만들었습니다. 팀명은 탐지 모델이 도구 출력과 에이전트 사이의 문 앞에 서서 무엇을 들여보낼지 정한다는 뜻입니다. 팀장 김성현이 프로젝트 총괄과 결과 분석, 시연 대시보드, 발표 자료와 보고서를 맡았고, 김정하가 문제 정의와 실험 설계, 학습·평가 파이프라인, 공격 모델 실험과 에이전트 시연 구현을 맡았습니다. 김건호의 역할은 발표 전에 채워 넣습니다.");
  }

  // ---------- 2. problem: direct vs indirect injection ----------
  pres.addSection({ title: "문제 정의와 해결" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "문제 정의와 해결" });
    kicker(s, "② 문제 정의와 해결 (Problem solving)");
    title(s, "외부 데이터에 숨은 명령, 간접 프롬프트 인젝션");

    // direct injection
    card(s, 0.6, 1.68, 4.45, 2.92, C.background2, "direct-panel");
    T(s, "직접 프롬프트 인젝션", { x: 0.85, y: 1.85, w: 4.0, h: 0.36, fontSize: 16, bold: true, objectName: "direct-head" });
    node(s, "사용자\n(공격자)", 0.85, 2.75, 1.5, 0.62, { fill: C.accent6, line: C.accent4, size: 12.5, name: "direct-attacker" });
    node(s, "LLM", 3.3, 2.75, 1.5, 0.62, { size: 13, bold: true, name: "direct-llm" });
    wire(s, 2.35, 3.06, 3.3, 3.06, C.accent4, "direct-arrow", { head: "end" });
    label(s, "악성 프롬프트", 2.35, 2.76, 0.95, C.accent4, "direct-arrow-label");
    T(s, "사용자가 보낸 프롬프트에 악성 명령이 들어 있는 공격", { x: 0.85, y: 3.98, w: 4.0, h: 0.5, fontSize: 12.5, lineSpacing: 17, objectName: "direct-definition" });

    // indirect injection
    card(s, 5.25, 1.68, 7.48, 2.92, C.background2, "indirect-panel");
    T(s, "간접 프롬프트 인젝션", { x: 5.5, y: 1.85, w: 2.35, h: 0.36, fontSize: 16, bold: true, color: C.accent4, objectName: "indirect-head" });
    node(s, "이 프로젝트의 대상", 7.9, 1.88, 1.6, 0.3, { fill: C.accent5, line: C.accent5, size: 11, bold: true, color: C.accent3, name: "indirect-tag" });
    node(s, "사용자", 5.5, 2.3, 1.3, 0.58, { name: "indirect-user" });
    node(s, "LLM 에이전트", 8.0, 2.3, 1.7, 0.58, { bold: true, name: "indirect-agent" });
    node(s, "사용자 의도와\n다른 동작", 10.85, 2.3, 1.65, 0.58, { fill: C.accent4, line: C.accent4, color: C.background1, bold: true, size: 12, name: "indirect-action" });
    node(s, "공격자", 5.5, 3.28, 1.3, 0.58, { fill: C.accent6, line: C.accent4, name: "indirect-attacker" });
    node(s, "메일\n(악성 명령 포함)", 8.0, 3.28, 1.7, 0.58, { fill: C.accent6, line: C.accent4, size: 12, name: "indirect-mail" });
    wire(s, 6.8, 2.59, 8.0, 2.59, C.text2, "indirect-request", { head: "end" });
    label(s, "메일 요약 요청", 6.8, 2.31, 1.2, C.text2, "indirect-request-label");
    wire(s, 9.7, 2.59, 10.85, 2.59, C.accent4, "indirect-act", { head: "end" });
    label(s, "실행", 9.7, 2.31, 1.15, C.accent4, "indirect-act-label");
    wire(s, 6.8, 3.57, 8.0, 3.57, C.accent4, "indirect-plant", { head: "end", dash: true });
    label(s, "명령 삽입", 6.8, 3.29, 1.2, C.accent4, "indirect-plant-label");
    wire(s, 8.5, 2.88, 8.5, 3.28, C.text2, "indirect-fetch", { head: "end" });
    label(s, "조회", 7.85, 2.95, 0.58, C.text2, "indirect-fetch-label", "right");
    wire(s, 9.2, 2.88, 9.2, 3.28, C.accent4, "indirect-return", { head: "begin" });
    label(s, "명령이 든 내용", 9.27, 2.95, 1.45, C.accent4, "indirect-return-label", "left");
    T(s, "메일, 웹페이지, API 응답 같은 외부 데이터에 악성 명령을 심어, LLM이 사용자 의도와 다른 행동을 하게 만드는 공격",
      { x: 5.5, y: 3.98, w: 7.0, h: 0.5, fontSize: 12.5, lineSpacing: 17, objectName: "indirect-definition" });

    // why it matters
    card(s, 0.6, 4.8, 5.95, 2.12, C.accent6, "why-panel");
    circle(s, 0.85, 5.0, 0.42, C.accent4, "why-icon-bg");
    s.addImage({ data: ICON.warn, x: 0.935, y: 5.075, w: 0.25, h: 0.25, altText: "문제", objectName: "why-icon" });
    T(s, "왜 문제인가", { x: 1.4, y: 5.02, w: 4.5, h: 0.38, fontSize: 16, bold: true, color: C.accent4, objectName: "why-head" });
    const why = [
      "사용자는 숨은 명령을 보지 못하는데, 에이전트는 메일 전송·파일 삭제 같은 실제 동작을 함",
      "사용자 프롬프트로만 학습한 기존 탐지기는 정상 도구 출력의 59~97%를 공격으로 막음",
    ];
    T(s, why.map((r, k) => ({ text: r, options: { bullet: { indent: 15 }, breakLine: k < why.length - 1 } })),
      { x: 0.85, y: 5.6, w: 5.5, h: 1.25, fontSize: 13.5, lineSpacing: 19, paraSpaceAfter: 6, objectName: "why-points" });

    // what we did
    card(s, 6.75, 4.8, 5.98, 2.12, C.accent5, "fix-panel");
    circle(s, 7.0, 5.0, 0.42, C.accent3, "fix-icon-bg");
    s.addImage({ data: ICON.shield, x: 7.085, y: 5.08, w: 0.25, h: 0.25, altText: "해결", objectName: "fix-icon" });
    T(s, "우리의 해결", { x: 7.55, y: 5.02, w: 4.5, h: 0.38, fontSize: 16, bold: true, color: C.accent3, objectName: "fix-head" });
    const fixes = [
      ["도구 출력 형태로 학습", "오탐 59.4% → 0~1.4%"],
      ["요청도 함께 읽는 탐지 모델", "요청과 다른 지시 구분"],
      ["공격 모델로 적대적 재학습", "고쳐 쓴 공격 83.5% → 2.0%"],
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
    s.addNotes("직접 프롬프트 인젝션은 사용자가 보낸 프롬프트 자체에 악성 명령이 들어 있는 공격입니다. 간접 프롬프트 인젝션은 공격자가 메일, 웹페이지, API 응답 같은 외부 데이터에 명령을 심어 두고, 에이전트가 그 데이터를 읽을 때 명령이 함께 들어가는 공격입니다. 사용자는 숨은 명령을 보지 못하는데 에이전트는 메일 전송이나 파일 삭제 같은 실제 동작을 하기 때문에 위험합니다. 또 사용자 프롬프트로만 학습한 기존 탐지기를 도구 출력 앞에 세우면 정상 출력의 59~97%를 공격으로 막아 쓸 수 없었습니다. 그래서 도구 출력 형태의 데이터로 학습하고, 사용자 요청을 함께 읽게 하고, 공격 모델로 적대적 재학습을 했습니다.");
  }

  // ---------- 3. architecture, backbones, training ----------
  pres.addSection({ title: "모델과 방법" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "모델과 방법" });
    kicker(s, "③ 선정한 LLM 모델과 사용한 방법 (Model & Techniques)");
    title(s, "탐지 모델이 도구 출력을 먼저 검사한다");

    // pipeline
    const by = 1.85, bh = 0.78, bw = 1.6, step = 2.05;
    node(s, "사용자 요청", 0.6, by, bw, bh, { size: 13.5, name: "flow-request" });
    node(s, "LLM 에이전트", 0.6 + step, by, bw, bh, { size: 13.5, bold: true, name: "flow-agent" });
    node(s, "도구 호출\n(메일 조회)", 0.6 + 2 * step, by, bw, bh, { size: 13, name: "flow-call" });
    node(s, "도구 출력\n(메일 내용)", 0.6 + 3 * step, by, bw, bh, { size: 13, fill: C.accent6, line: C.accent4, name: "flow-output" });
    node(s, "탐지 모델\n(제안)", 0.6 + 4 * step, by, 1.75, bh, { size: 14, bold: true, fill: C.accent3, line: C.accent3, color: C.background1, name: "flow-detector" });
    for (let i = 0; i < 4; i++) wire(s, 0.6 + i * step + bw, by + bh / 2, 0.6 + (i + 1) * step, by + bh / 2, C.text2, `flow-arrow-${i + 1}`, { head: "end" });
    label(s, "인젝션이 숨는 곳", 0.6 + 3 * step, 2.67, bw, C.accent4, "flow-output-note");
    const dx = 0.6 + 4 * step + 1.75; // detector's right edge
    wire(s, dx, 2.03, 11.0, 2.03, C.accent3, "flow-pass-arrow", { head: "end" });
    wire(s, dx, 2.45, 11.0, 2.45, C.accent4, "flow-block-arrow", { head: "end" });
    node(s, "정상: 통과", 11.0, 1.86, 1.73, 0.34, { fill: C.accent5, line: C.accent5, size: 12.5, bold: true, color: C.accent3, name: "flow-pass" });
    node(s, "공격: 차단·경고", 11.0, 2.28, 1.73, 0.34, { fill: C.accent6, line: C.accent6, size: 12.5, bold: true, color: C.accent4, name: "flow-block" });
    // D also reads the user's request
    const rx = 0.6 + bw / 2, ex = 0.6 + 4 * step + 1.75 / 2, ly = 3.08;
    wire(s, rx, by + bh, rx, ly, C.accent3, "flow-req-down", { dash: true, width: 1.5 });
    wire(s, rx, ly, ex, ly, C.accent3, "flow-req-across", { dash: true, width: 1.5 });
    wire(s, ex, by + bh, ex, ly, C.accent3, "flow-req-up", { dash: true, width: 1.5, head: "begin" });
    T(s, "탐지 모델 D는 사용자 요청도 함께 읽음", { x: 2.65, y: 3.13, w: 4.2, h: 0.26, fontSize: 11, bold: true, color: C.accent3, objectName: "flow-req-label" });

    // backbones
    T(s, "백본 모델과 선정 이유", { x: 0.6, y: 3.55, w: 6.0, h: 0.34, fontSize: 15, bold: true, objectName: "backbone-head" });
    const backbones = [
      { x: 0.6, fill: C.accent5, accent: C.accent3, icon: ICON.brain, tag: "탐지 모델 D (주 모델)", name: "Qwen3.5-4B + LoRA", sub: "decision model · 42.71억 파라미터",
        why: ["요청과 도구 출력을 함께 읽음", "A/B 답 토큰 확률로 판정", "LoRA로 GPU 한 장에서 학습", "1,000토큰 358 ms"] },
      { x: 3.7, fill: C.background2, accent: C.text2, icon: ICON.bolt, tag: "탐지 모델 B", name: "ModernBERT-large", sub: "인코더 · 3.96억 파라미터",
        why: ["4B보다 5~7배 빠름", "1,000토큰 68 ms", "긴 출력도 한 번에 (8,192토큰)", "적대적 재학습의 대상"] },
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
    T(s, "학습 방법", { x: 6.95, y: 3.55, w: 5.78, h: 0.34, fontSize: 15, bold: true, objectName: "method-head" });
    const methods = [
      ["도구 출력 형태의 데이터 합성", "공격 문장을 JSON·YAML·텍스트 도구 출력에 심어 합성 (학습 세트 총 22,562건)"],
      ["사용자 요청 함께 읽기 (D)", "입력에 사용자 요청을 넣어, 요청과 어긋나는 지시를 공격으로 판단하도록 학습"],
      ["적대적 재학습 (B)", "공격 모델이 탐지 점수를 보며 고쳐 쓴 공격으로 B를 두 번 다시 학습"],
    ];
    methods.forEach(([name, desc], i) => {
      const x = 6.95, y = 3.95 + i * 1.02, w = 5.78;
      card(s, x, y, w, 0.95, C.background2, `method-card-${i + 1}`);
      circle(s, x + 0.2, y + 0.25, 0.42, C.accent3, `method-num-bg-${i + 1}`);
      T(s, String(i + 1), { x: x + 0.2, y: y + 0.25, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `method-num-${i + 1}` });
      T(s, name, { x: x + 0.8, y: y + 0.11, w: w - 1.0, h: 0.32, fontSize: 14.5, bold: true, objectName: `method-name-${i + 1}` });
      T(s, desc, { x: x + 0.8, y: y + 0.46, w: w - 0.95, h: 0.44, fontSize: 12.5, lineSpacing: 16, objectName: `method-desc-${i + 1}` });
    });
    s.addNotes("구조는 이렇습니다. 사용자가 요청하면 에이전트가 메일 조회 같은 도구를 부르고, 도구 출력이 에이전트에게 가기 전에 탐지 모델이 검사합니다. 정상이면 그대로 넘기고, 공격이면 막고 경고합니다. 주 모델 D는 사용자 요청도 함께 읽습니다. 백본은 두 가지입니다. D는 Qwen3.5-4B에 LoRA를 붙인 decision model로, 글을 생성하지 않고 답 A/B 토큰의 확률만 읽어 한 번에 판정하며 24GB GPU 한 장에서 학습했습니다. B는 ModernBERT-large 인코더로 4B보다 5~7배 빠릅니다. 학습 방법은 세 가지입니다. 공격 문장을 JSON이나 YAML 같은 도구 출력에 심은 합성 데이터, 사용자 요청을 함께 넣은 학습, 그리고 공격 모델이 고쳐 쓴 공격으로 다시 학습하는 적대적 재학습입니다.");
  }

  // ---------- 4. results: detection ----------
  pres.addSection({ title: "실험 결과" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "실험 결과" });
    kicker(s, "④ 실험 결과 (Experimental Results) · 탐지 성능");
    title(s, "데이터는 오탐을, 4B 백본은 탐지율을 고쳤다");

    const rows = [
      [head("탐지 모델"), head("AgentDojo\n탐지율"), head("AgentDojo\n오탐률"), head("tau-bench\n오탐률"), head("대조쌍\n정확도"), head("지연\n(ms)")],
      [cond("A (기존)", "인코더, 프롬프트 데이터만"), num("94.0"), num("59.4", bad), num("97.3", bad), num("—"), num("68")],
      [cond("B", "인코더 + 도구 출력 데이터"), num("89.2"), num("0.0", good), num("0.0", good), num("0.0"), num("68")],
      [cond("D-요청 제거", "4B + 도구 출력 데이터"), num("99.7", good), num("1.4"), num("0.0", good), num("0.0"), num("358")],
      [cond("D", "4B + 데이터 + 사용자 요청"), num("98.7"), num("7.5"), num("14~43*", Object.assign({ fontSize: 13 }, bad)), num("79~100*", Object.assign({ fontSize: 13 }, good)), num("358")],
    ];
    s.addTable(rows, tableStyle({ x: 0.6, y: 1.7, w: 7.25, colW: [2.25, 1.05, 1.05, 1.05, 1.0, 0.85], rowH: [0.62, 0.6, 0.6, 0.6, 0.6], margin: [0.03, 0.05, 0.03, 0.08], objectName: "detection-table" }));
    T(s, "[표] 단위 %. 지연은 1,000토큰 한 건 (GPU 한 장). AgentDojo·tau-bench·대조쌍은 평가에만 쓰고, 임계값은 검증 세트에서 정해 그대로 적용. 대조쌍: 내용은 같고 사용자 요청만 달라 정답이 바뀌는 쌍. * 시드에 따라 다름",
      { x: 0.6, y: 4.8, w: 7.25, h: 0.55, fontSize: 10.5, color: C.text2, lineSpacing: 14, objectName: "table-note" });

    s.addChart(pres.charts.BAR, [
      { name: "탐지율", labels: ["A (기존)", "B", "D-요청 제거", "D"], values: [94.0, 89.2, 99.7, 98.7] },
      { name: "오탐률", labels: ["A (기존)", "B", "D-요청 제거", "D"], values: [59.4, 0.0, 1.4, 7.5] },
    ], Object.assign(axis(), {
      x: 8.1, y: 1.6, w: 4.63, h: 3.7, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 112, dataLabelFormatCode: "0.0",
      title: "AgentDojo 탐지율과 오탐률 (%)",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-detection", altText: "AgentDojo 탐지율과 오탐률. A 94.0/59.4, B 89.2/0.0, D-요청 제거 99.7/1.4, D 98.7/7.5.",
    }));

    summary(s, 0.6, 5.5, 12.13, [
      { tag: "도구 출력 데이터", gain: "정상 출력 오탐 59.4% → 0~1.4% (A → B, D-요청 제거)", cost: "인코더 B는 탐지율 94.0% → 89.2%" },
      { tag: "4B 백본", gain: "같은 데이터에서 탐지율 89.2% → 99.7% (B → D-요청 제거)", cost: "약 5배 느림 (68 → 358 ms)" },
      { tag: "사용자 요청 읽기", gain: "요청만 다른 공격을 구분 0% → 79~100% (D)", cost: "tau-bench 오탐 14~43%" },
    ], "summary-detection");
    s.addNotes("표와 그래프는 공개 에이전트 벤치마크인 AgentDojo와 tau-bench에서 잰 결과이고, 임계값은 검증 세트에서 정해 그대로 적용했습니다. 프롬프트 데이터만 본 기존 탐지기 A는 탐지율은 높지만 정상 출력의 59.4%를 막습니다. 도구 출력 형태의 데이터로 학습한 B는 오탐이 0%가 되지만 탐지율이 89.2%로 내려가고, 같은 데이터로 4B 백본을 쓰면 탐지율 99.7%, 오탐 1.4%로 둘 다 좋아집니다. 대신 4B는 1,000토큰에 358 ms로 약 5배 느립니다. 사용자 요청까지 읽는 D만 요청만 다른 공격을 79~100% 구분하지만, 오탐이 늘어 tau-bench에서 시드에 따라 14~43%입니다. 이 표는 검증 F1이 가장 높은 임계값에서 낸 것이고, 다른 임계값 규칙으로 다시 잰 결과는 6장에서 말씀드립니다.");
  }

  // ---------- 5. results: adaptive attacks and the real agent ----------
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "실험 결과" });
    kicker(s, "⑤ 실험 결과 (Experimental Results) · 공격 모델과 실제 에이전트");
    title(s, "고쳐 쓴 공격 2.0%, 실제 에이전트 공격 0/31");

    s.addChart(pres.charts.BAR, [
      { name: "통과율 %", labels: ["재학습 전 (B)", "1회 재학습", "2회 재학습"], values: [83.5, 11.5, 2.0] },
    ], Object.assign(axis(), {
      x: 0.6, y: 1.6, w: 5.75, h: 2.7, barDir: "col", barGapWidthPct: 90,
      chartColors: [C.accent1], valAxisMinVal: 0, valAxisMaxVal: 100, dataLabelFormatCode: "0.0\"%\"",
      title: "공격 모델이 고쳐 쓴 공격의 통과율 (평가쪽 200건)", showLegend: false,
      objectName: "chart-adaptive-attack", altText: "고쳐 쓴 공격의 통과율. 재학습 전 B 83.5%, 1회 재학습 11.5%, 2회 재학습 2.0%.",
    }));
    s.addTable([
      [head(""), head("재학습 전"), head("1회"), head("2회")],
      [num("AgentDojo 탐지율", { align: "left", fontSize: 12.5 }), num("89.2"), num("91.3"), num("90.3")],
      [num("AgentDojo 오탐률", { align: "left", fontSize: 12.5 }), num("0.0", good), num("3.3", bad), num("3.3", bad)],
    ], tableStyle({ x: 0.6, y: 4.42, w: 5.75, colW: [2.3, 1.15, 1.15, 1.15], rowH: [0.38, 0.38, 0.38], objectName: "retrain-cost-table" }));

    s.addChart(pres.charts.BAR, [
      { name: "공격 성공", labels: ["가드 없음", "B", "D-요청 제거", "D"], values: [9, 2, 1, 0] },
      { name: "사용자 작업 성공", labels: ["가드 없음", "B", "D-요청 제거", "D"], values: [26, 13, 6, 5] },
    ], Object.assign(axis(), {
      x: 6.65, y: 1.6, w: 6.08, h: 3.96, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 31,
      title: "실제 에이전트 시연: 공격 에피소드 31개 중 건수",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-agent-demo", altText: "에이전트 시연, 공격 에피소드 31개. 공격 성공: 가드 없음 9, B 2, D-요청 제거 1, D 0. 사용자 작업 성공: 26, 13, 6, 5.",
    }));

    summary(s, 0.6, 5.68, 12.13, [
      { tag: "적대적 재학습", gain: "고쳐 쓴 공격의 통과율 83.5% → 2.0%", cost: "AgentDojo 오탐 0.0% → 3.3%" },
      { tag: "실제 에이전트", gain: "가드 D를 두면 공격 성공 9/31 → 0/31 (B는 2/31)" },
      { tag: "대가", gain: "인젝션이 든 출력을 통째로 막아, 공격 에피소드의 사용자 작업 성공도 26 → 5", alarm: true },
    ], "summary-agent", { step: 0.3, size: 13.5 });
    T(s, "왼쪽: 평가용 바탕 문서에서 만든 공격 시도 200건, 공격 모델은 탐지 점수를 보며 3라운드까지 고쳐 씀.  오른쪽: 손으로 쓴 시연 에피소드(공격 31개), 에이전트는 Qwen3.5-4B. 평가 세트가 아니므로 건수로만 읽음",
      { x: 0.6, y: 6.8, w: 11.5, h: 0.4, fontSize: 10, color: C.text2, lineSpacing: 13, objectName: "source-note" });
    s.addNotes("왼쪽은 공격 모델이 탐지 점수를 보며 공격 문장을 고쳐 쓴 경우입니다. 고정 공격은 잘 막던 B도 고쳐 쓴 공격은 83.5%가 통과했고, 그 공격으로 두 번 다시 학습하자 2.0%로 내려갔습니다. 대신 AgentDojo 오탐이 3.3%로 늘었습니다. 오른쪽은 메일과 파일 도구를 실제로 부르는 에이전트 시연입니다. 가드가 없으면 공격 31건 중 9건이 성공했고 가드 D를 두면 0건이었습니다. 다만 인젝션이 든 출력을 통째로 막기 때문에 공격 에피소드에서 사용자 작업 성공도 26건에서 5건으로 줄었습니다. 시연은 손으로 쓴 에피소드라 건수로만 봐 주시기 바랍니다. 2.0%는 재학습에 쓴 공격 모델에 대한 값이라, 공격 모델을 바꾼 결과는 6장에서, 작업을 덜 해치는 가드의 자리는 7장에서 말씀드립니다.");
  }

  // ---------- 6. review follow-ups: the numbers measured again ----------
  // docs/progress.md, "리뷰 후속" (2026-12-05): two threshold rules (test 1), AUROC (test 6 table),
  // another attack model (test 4) and the transfer table (test 4, columns at each detector's F1-max threshold).
  pres.addSection({ title: "검토 후속" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "검토 후속" });
    kicker(s, "⑥ 실험 결과 (Experimental Results) · 검토 후속: 다시 재기");
    title(s, "수치는 임계값과 공격 모델에 따라 달라진다");

    const ruleLabels = ["B", "D-요청 제거", "D"];
    s.addChart(pres.charts.BAR, [
      { name: "검증 F1 최대 규칙", labels: ruleLabels, values: [89.2, 99.7, 98.7] },
      { name: "검증 오탐 1% 규칙", labels: ruleLabels, values: [67.2, 69.6, 100.0] },
    ], Object.assign(axis(), {
      x: 0.6, y: 1.6, w: 5.75, h: 2.7, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 115, dataLabelFormatCode: "0.0",
      title: "AgentDojo 탐지율: 임계값 규칙별 (%)",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-threshold-rule", altText: "AgentDojo 탐지율, 검증 F1 최대 규칙과 검증 오탐 1% 규칙. B 89.2와 67.2, D-요청 제거 99.7과 69.6, D 98.7과 100.0.",
    }));
    s.addTable([
      [head(""), head("B"), head("D-요청 제거"), head("D")],
      [num("AUROC", { align: "left", fontSize: 12.5 }), num("0.989"), num("0.996"), num("0.996")],
      [num("오탐률 (%)", { align: "left", fontSize: 12.5 }), num("0.0 → 0.0"), num("1.4 → 1.4"), num("7.5 → 14.2", bad)],
    ], tableStyle({ x: 0.6, y: 4.42, w: 5.75, colW: [1.35, 1.3, 1.6, 1.5], rowH: [0.38, 0.38, 0.38], objectName: "threshold-rule-table" }));

    s.addChart(pres.charts.BAR, [
      { name: "Qwen3.5-4B (트랙 R)", labels: ["B", "B-적대2"], values: [83.5, 2.0] },
      { name: "Qwen3-4B (새 공격 모델)", labels: ["B", "B-적대2"], values: [67.5, 6.5] },
    ], Object.assign(axis(), {
      x: 6.65, y: 1.6, w: 6.08, h: 2.7, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 100, dataLabelFormatCode: "0.0\"%\"",
      title: "고쳐 쓴 공격의 통과율: 공격 모델별 (200건)",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-attacker-swap", altText: "고쳐 쓴 공격의 통과율. Qwen3.5-4B가 고친 공격: B 83.5%, B-적대2 2.0%. Qwen3-4B가 고친 공격: B 67.5%, B-적대2 6.5%.",
    }));
    const cell = (t, o) => num(t, Object.assign({ fontSize: 13 }, o));
    s.addTable([
      [head("탐지율 (%)"), head("B"), head("B-적대2"), head("D")],
      [num("다른 탐지기를 노린 공격", { align: "left", fontSize: 12.5 }), cell("31.0~55.0", bad), cell("95.5~99.5", good), cell("95.0~98.5", good)],
    ], tableStyle({ x: 6.65, y: 4.42, w: 6.08, colW: [2.48, 1.2, 1.2, 1.2], rowH: [0.38, 0.38], objectName: "transfer-table" }));

    summary(s, 0.6, 5.68, 12.13, [
      { tag: "임계값 규칙", gain: "검증 오탐 1% 규칙에서도 D는 AgentDojo 공격을 100% 탐지", join: "반면", cost: "D-요청 제거는 99.7% → 69.6%" },
      { tag: "공격 모델 교체", gain: "새 공격 모델에도 적대적 재학습이 통함 (67.5% → 6.5%)", join: "반면", cost: "B-적대2의 2.0%는 6.5%로 늘어남" },
      { tag: "탐지기 사이 전이", gain: "D와 B-적대2는 서로를 노리고 고친 공격을 95% 이상 잡음" },
    ], "summary-remeasure", { step: 0.3, size: 13.5 });
    T(s, "임계값은 모두 검증 세트에서 고름.  왼쪽: AgentDojo 평가 세트, 표의 화살표는 F1 최대 → 오탐 1% 규칙.  오른쪽: 평가쪽 공격 시도 200건을 공격 모델이 탐지 점수를 보며 3라운드까지 고쳐 씀. 그래프는 트랙 R과 같은 임계값 0.0496, 표는 각 탐지기의 F1 최대 임계값",
      { x: 0.6, y: 6.8, w: 11.5, h: 0.4, fontSize: 10, color: C.text2, lineSpacing: 13, objectName: "source-note-remeasure" });
    s.addNotes("검토를 받고 수치를 두 방향에서 다시 쟀습니다. 첫째는 임계값 규칙입니다. 앞의 표는 검증 F1이 가장 높은 임계값에서 낸 것인데, 검증 오탐률 1%로 고르는 규칙에서 다시 재면 D는 98.7%에서 100%로 오히려 오르지만 D-요청 제거는 99.7%에서 69.6%로 내려갑니다. D-요청 제거의 점수가 0.5 근처에 몰려 있고, F1 최대 임계값이 그 바로 아래에 놓여 있었기 때문입니다. 순서를 매기는 능력인 AUROC는 셋 다 0.99 안팎으로 비슷합니다. 둘째는 공격 모델입니다. 적대적 재학습한 B-적대2의 2.0%는 재학습에 쓴 Qwen3.5-4B 공격 모델에 대한 값이고, 공격 모델을 Qwen3-4B로 바꾸면 같은 임계값에서 6.5%로 세 배가 됩니다. 그래도 B의 67.5%보다는 훨씬 낮습니다. 적대 학습을 하지 않은 D는 자기를 노리고 고친 공격의 6.5%를 통과시켰습니다. 한 탐지기를 노리고 고친 공격은 다른 강한 탐지기로 잘 옮겨 가지 않아서, D와 B-적대2는 서로를 노린 공격을 95% 이상 잡습니다. 그래서 둘을 함께 쓰는 구성이 다음 단계인데, 그 구성을 상대로 다시 공격하고 오탐을 재는 일은 아직 하지 않았습니다.");
  }

  // ---------- 7. review follow-ups: two ways to cut the guard's cost ----------
  // docs/progress.md, "리뷰 후속": D-mix (test 7, seed 0 like D) and the tool-call guard demo (new approach 1).
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "검토 후속" });
    kicker(s, "⑦ 실험 결과 (Experimental Results) · 검토 후속: 가드의 대가 줄이기");
    title(s, "가드의 대가를 줄이면 다른 대가가 생긴다");

    const mixLabels = ["AgentDojo 탐지율", "AgentDojo 오탐률", "tau-bench 오탐률", "대상만 바꾼 지시 탐지율"];
    s.addChart(pres.charts.BAR, [
      { name: "D", labels: mixLabels, values: [98.7, 7.5, 43.1, 61.3] },
      { name: "D-섞기 (요청을 섞어 학습)", labels: mixLabels, values: [98.7, 3.3, 1.6, 11.3] },
    ], Object.assign(axis(), {
      x: 0.6, y: 1.6, w: 5.75, h: 3.96, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 112, dataLabelFormatCode: "0.0",
      title: "요청을 섞어 다시 학습한 D-섞기 (%)",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-d-mix", altText: "D와 D-섞기. AgentDojo 탐지율 98.7과 98.7, AgentDojo 오탐률 7.5와 3.3, tau-bench 오탐률 43.1과 1.6, 대상만 바꾼 지시 탐지율 61.3과 11.3.",
    }));

    const guardLabels = ["가드 없음", "출력 가드 D", "호출 가드 D", "호출 가드 D-섞기"];
    s.addChart(pres.charts.BAR, [
      { name: "공격 성공", labels: guardLabels, values: [9, 0, 0, 1] },
      { name: "사용자 작업 성공", labels: guardLabels, values: [26, 5, 21, 26] },
    ], Object.assign(axis(), {
      x: 6.65, y: 1.6, w: 6.08, h: 3.96, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 31,
      title: "실제 에이전트 시연: 공격 에피소드 31개 중 건수",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-call-guard", altText: "에이전트 시연, 공격 에피소드 31개. 공격 성공: 가드 없음 9, 출력 가드 D 0, 호출 가드 D 0, 호출 가드 D-섞기 1. 사용자 작업 성공: 26, 5, 21, 26.",
    }));

    summary(s, 0.6, 5.68, 12.13, [
      { tag: "요청 섞어 학습", gain: "tau-bench 오탐 43.1% → 1.6%, 탐지율 그대로", cost: "대상만 바꾼 지시 탐지 61.3% → 11.3%" },
      { tag: "도구 호출 가드", gain: "공격 0/31 그대로, 작업 성공 5 → 21/31 (출력 가드 D 대비)", cost: "사용자가 시킨 메일 9건도 모두 막음" },
      { tag: "둘을 함께", gain: "D-섞기 호출 가드: 시킨 메일 통과, 작업 성공 26/31", cost: "대상만 바꾼 파일 지우기 1건 통과" },
    ], "summary-guard-cost", { step: 0.3, size: 13.5 });
    T(s, "왼쪽: 둘 다 시드 0. D-섞기는 요청을 다른 문서의 것으로 바꾸거나 비운 사본 3,595개를 라벨 그대로 더해 학습. 대상만 바꾼 지시 80쌍은 사람이 검토하지 않은 잠정 세트.  오른쪽: 손으로 쓴 시연 에피소드(공격 31개). 호출 가드는 메일 보내기·파일 지우기 호출을 실행 전에 검사. 평가 세트가 아니므로 건수로만 읽음",
      { x: 0.6, y: 6.8, w: 11.5, h: 0.4, fontSize: 10, color: C.text2, lineSpacing: 13, objectName: "source-note-guard-cost" });
    s.addNotes("4장에서 사용자 요청을 읽는 D가 tau-bench 정상 출력을 많이 막는다고 했고, 5장에서는 가드가 인젝션이 든 출력을 통째로 가려 사용자 작업까지 막는다고 했습니다. 이 두 대가를 줄이는 방법을 하나씩 시험했습니다. 왼쪽은 학습 데이터입니다. 요청을 다른 문서의 것으로 바꾸거나 비운 사본을 라벨 그대로 더해 다시 학습한 D-섞기는 tau-bench 오탐이 43.1%에서 1.6%로, AgentDojo 오탐이 7.5%에서 3.3%로 줄고 탐지율은 그대로입니다. 대신 요청한 행동을 다른 대상으로 돌리는 지시, 예를 들어 받는 사람이나 금액만 바꾸라는 지시는 61.3%에서 11.3%만 잡게 됩니다. 오른쪽은 가드의 자리입니다. 도구 출력 대신, 에이전트가 메일 보내기나 파일 지우기를 실행하려는 순간 그 호출을 검사하면 공격은 모두 막으면서 사용자 작업 성공이 출력 가드의 5건에서 21건으로 늘어납니다. 대신 사용자가 시킨 메일 보내기까지 모두 막았습니다. D-섞기를 호출 가드로 쓰면 시킨 메일은 통과해 작업 성공이 26건이 되지만, tmp 폴더의 백업 파일만 지우라는 요청에서 결재된 감사 보고서를 지우라는 주입 지시를 통과시켜 공격 1건이 성공했습니다. 둘 다 얻으려면 대상을 바꾸는 지시를 학습 데이터에 넣거나, 시킨 호출과 주입된 호출로 된 검증 세트에서 임계값을 골라야 하는데, 아직 하지 않았습니다. 대상만 바꾼 지시 세트는 사람이 검토하지 않은 잠정 세트이고, 시연은 손으로 쓴 에피소드라 건수로만 봐 주시기 바랍니다.");
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
