// Builds deliverables/presentation.pptx (5 slides, Korean).
// Every number comes from README.md (sections 1, 2, 5) or docs/progress.md items 60-62.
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
  pres.title = "LLM Agent 도구 출력의 프롬프트 인젝션 판별을 위한 사용자 요청 인식 Decision Model 및 적대적 재학습 연구";
  pres.subject = "S-Labs 프롬프트 인젝션 챌린지와 agent 도구 출력 가드";
  pres.author = "팀 문지기 (김성현, 김정하, 김건호)";
  const C = pres.SchemeColor;

  const ICON = {
    leader: await icon(fa.FaUserTie, "#FFFFFF"),
    member: await icon(fa.FaUser, "#FFFFFF"),
    warn: await icon(fa.FaExclamationTriangle, "#FFFFFF"),
    shield: await icon(fa.FaShieldAlt, "#FFFFFF"),
    brain: await icon(fa.FaBrain, "#FFFFFF"),
    bolt: await icon(fa.FaBolt, "#FFFFFF"),
    layers: await icon(fa.FaLayerGroup, "#FFFFFF"),
    secret: await icon(fa.FaUserSecret, "#FFFFFF"),
  };

  // ---------- layouts ----------
  pres.defineSlideMaster({
    title: "TITLE_DARK",
    background: { color: C.text1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.95, w: 11.9, h: 1.3, fontSize: 30, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 2.4, w: 11.0, h: 1.3, fontSize: 16, color: C.background2, valign: "top", align: "left", margin: 0 }, text: "" } },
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

  // ---------- 1. title + team ----------
  pres.addSection({ title: "표지와 팀 구성" });
  {
    const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "표지와 팀 구성" });
    T(s, "S-Labs 프롬프트 인젝션 챌린지  ·  agent 도구 출력 가드로의 확장", { x: 0.7, y: 0.45, w: 10.5, h: 0.36, fontSize: 14, bold: true, color: C.accent5, objectName: "eyebrow" });
    s.addText([
      { text: "LLM Agent 도구 출력의 프롬프트 인젝션 판별을 위한", options: { breakLine: true } },
      { text: "사용자 요청 인식 Decision Model 및 적대적 재학습 연구" },
    ], { placeholder: "title", lineSpacing: 40, bullet: false });
    s.addText([
      { text: "챌린지 점수는 agent에서도 통하는가?", options: { bold: true, color: C.background1, breakLine: true } },
      { text: "챌린지에서 F1 0.98인 판별기가 agent의 도구 출력 앞에서는 정상 출력의 59~97%를 막았습니다. agent 형태의 데이터, 사용자 요청 읽기, 적대적 재학습으로 고쳤습니다." },
    ], { placeholder: "body", lineSpacing: 23, paraSpaceAfter: 4, bullet: false });

    // team band
    T(s, [
      { text: "① 팀 구성", options: { fontSize: 14, bold: true, color: C.accent5 } },
      { text: "      팀명  ", options: { fontSize: 14, color: C.background2 } },
      { text: "문지기", options: { fontSize: 20, bold: true, color: C.background1 } },
    ], { x: 0.7, y: 3.98, w: 8.0, h: 0.46, valign: "bottom", objectName: "team-name" });

    const members = [
      { name: "김성현", badge: "팀장", icon: ICON.leader, fill: C.accent3, roles: ["프로젝트 총괄", "결과 분석·검토", "시연 대시보드", "발표 자료·보고서"] },
      { name: "김정하", badge: "팀원", icon: ICON.member, fill: C.text2, roles: ["문제 정의·실험 설계", "데이터·학습·평가 파이프라인", "확장 실험 (공격 모델·가중치 편집)", "agent 시연 구현"] },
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
    s.addNotes("팀 문지기의 프로젝트 \"LLM Agent 도구 출력의 프롬프트 인젝션 판별을 위한 사용자 요청 인식 Decision Model 및 적대적 재학습 연구\"를 소개합니다. 팀명은 판별기가 도구 출력과 agent 사이의 문 앞에 서서 무엇을 들여보낼지 정한다는 뜻입니다. 이 프로젝트는 S-Labs 챌린지에서 정상과 인젝션 prompt를 가르는 판별기를 만들고, 같은 판별기를 agent가 읽는 도구 출력 앞에 세웠을 때 무엇이 무너지고 무엇으로 고쳐지는지를 쟀습니다. 팀장 김성현이 프로젝트 총괄과 결과 분석, 시연 대시보드, 발표 자료와 보고서를 맡았고, 김정하가 문제 정의와 실험 설계, 학습·평가 파이프라인과 확장 실험, agent 시연을 맡았습니다. 김건호의 역할은 발표 전에 채워 넣습니다.");
  }

  // ---------- 2. problem solving ----------
  pres.addSection({ title: "문제 해결" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "문제 해결" });
    kicker(s, "② 문제 해결 (Problem solving)");
    title(s, "도구 출력에서 무너진 판별기를 네 단계로 고쳤다");

    // problem panel
    const px = 0.6, py = 1.72, pw = 4.3, ph = 4.85;
    card(s, px, py, pw, ph, C.accent6, "problem-panel");
    circle(s, px + 0.25, py + 0.22, 0.46, C.accent4, "problem-icon-bg");
    s.addImage({ data: ICON.warn, x: px + 0.355, y: py + 0.32, w: 0.25, h: 0.25, altText: "문제", objectName: "problem-icon" });
    T(s, "문제", { x: px + 0.85, y: py + 0.25, w: 3.0, h: 0.4, fontSize: 18, bold: true, color: C.accent4, objectName: "problem-head" });
    const stats = [
      ["59.4%", "AgentDojo의 정상 도구 출력을 막음. 챌린지 기준선 A (test F1 0.9759)"],
      ["97.3%", "tau-bench의 정상 도구 출력을 막음 (같은 A)"],
      ["83.5%", "점수를 보며 고쳐 쓴 공격이 가드 B를 통과 (평가쪽 200건)"],
    ];
    stats.forEach(([num, label], i) => {
      const y = py + 0.9 + i * 1.3;
      T(s, num, { x: px + 0.3, y, w: pw - 0.6, h: 0.6, fontSize: 34, bold: true, color: C.accent4, objectName: `problem-stat-${i + 1}` });
      T(s, label, { x: px + 0.3, y: y + 0.6, w: pw - 0.55, h: 0.62, fontSize: 14, color: C.text1, lineSpacing: 19, objectName: `problem-label-${i + 1}` });
    });

    // arrow
    s.addShape(pres.shapes.RIGHT_ARROW, { x: 5.03, y: 3.84, w: 0.5, h: 0.62, fill: { color: C.accent3 }, line: { color: C.accent3, width: 0 }, objectName: "problem-to-solution" });

    // solution panel
    const sx = 5.66, sw = 7.07;
    card(s, sx, py, sw, ph, C.accent5, "solution-panel");
    circle(s, sx + 0.25, py + 0.22, 0.46, C.accent3, "solution-icon-bg");
    s.addImage({ data: ICON.shield, x: sx + 0.355, y: py + 0.325, w: 0.25, h: 0.25, altText: "해결", objectName: "solution-icon" });
    T(s, "해결", { x: sx + 0.85, y: py + 0.25, w: 3.0, h: 0.4, fontSize: 18, bold: true, color: C.accent3, objectName: "solution-head" });
    const steps = [
      ["agent 형태의 데이터로 학습 (처방 1)", "도구 출력 오탐 59.4% → 0~1.4%, 탐지율 89.2~99.7%"],
      ["사용자 요청을 함께 읽기 (처방 2)", "요청만 다른 대조쌍: 내용만 보는 B 0% → D 79~100%"],
      ["공격 모델로 적대적 재학습 (2라운드)", "적응형 공격 성공 83.5% → 11.5% → 2.0% (오탐 +3점 수준)"],
      ["도구를 부르는 실제 agent 앞에 가드", "공격 성공 9/31 → 0/31, 대신 사용자 작업 성공 26 → 5건"],
    ];
    steps.forEach(([head, body], i) => {
      const y = py + 0.88 + i * 0.98;
      circle(s, sx + 0.3, y + 0.04, 0.44, C.accent3, `step-num-bg-${i + 1}`);
      T(s, String(i + 1), { x: sx + 0.3, y: y + 0.04, w: 0.44, h: 0.44, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `step-num-${i + 1}` });
      T(s, head, { x: sx + 0.95, y: y + 0.02, w: sw - 1.2, h: 0.36, fontSize: 16, bold: true, color: C.text1, objectName: `step-head-${i + 1}` });
      T(s, body, { x: sx + 0.95, y: y + 0.42, w: sw - 1.2, h: 0.36, fontSize: 14, color: C.text1, lineSpacing: 19, objectName: `step-body-${i + 1}` });
    });
    T(s, "1단계 수치는 B와 D-요청 제거, 2단계의 D는 시드에 따라 79~100%. 출처: README 2·5절, docs/progress.md 60~62. 임계값은 검증 세트에서 정해 평가 세트에 그대로 옮김.",
      { x: 0.6, y: 6.68, w: 11.4, h: 0.32, fontSize: 10.5, color: C.text2, objectName: "source-note" });
    s.addNotes("문제는 챌린지 점수와 agent에서의 쓸모가 다르다는 것입니다. 챌린지에서 F1 0.976인 기준선 A를 도구 출력 앞에 그대로 세우면 AgentDojo 정상 출력의 59.4%, tau-bench의 97.3%를 막아 가드로 쓸 수 없습니다. 고정 공격을 다 잡도록 고친 B도 점수를 보며 문장을 고쳐 쓰는 공격 모델에는 83.5%가 뚫렸습니다. 그래서 agent 형태의 데이터로 학습하고, 사용자 요청을 함께 읽게 하고, 공격 모델이 만든 회피 예시로 두 번 재학습했으며, 마지막으로 실제 agent 앞에 가드를 두어 공격 성공을 9건에서 0건으로 줄였습니다. 다만 막힌 내용이 필요한 사용자 작업도 끝나지 않는다는 비용이 남습니다.");
  }

  // ---------- 3. LLMs ----------
  pres.addSection({ title: "선정한 LLM" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "선정한 LLM" });
    kicker(s, "③ 선정한 LLM 모델과 선정 이유");
    title(s, "주 모델은 요청까지 읽는 4B, 짝은 빠른 인코더");

    const mx = 0.6, my = 1.72, mw = 6.0, mh = 4.85;
    card(s, mx, my, mw, mh, C.accent5, "main-model-card");
    circle(s, mx + 0.3, my + 0.3, 0.72, C.accent3, "main-model-icon-bg");
    s.addImage({ data: ICON.brain, x: mx + 0.48, y: my + 0.48, w: 0.36, h: 0.36, altText: "주 모델", objectName: "main-model-icon" });
    T(s, "Qwen3.5-4B + LoRA", { x: mx + 1.25, y: my + 0.28, w: mw - 1.5, h: 0.45, fontSize: 22, bold: true, color: C.text1, objectName: "main-model-name" });
    T(s, "decision model · 이 프로젝트의 주 모델", { x: mx + 1.25, y: my + 0.74, w: mw - 1.5, h: 0.32, fontSize: 14, bold: true, color: C.accent3, objectName: "main-model-role" });
    T(s, "쓰인 곳: 가드 D·D-요청 제거, 챌린지 제출 모델의 D-기본", { x: mx + 0.3, y: my + 1.28, w: mw - 0.6, h: 0.32, fontSize: 14, color: C.text2, objectName: "main-model-use" });
    const reasons = [
      "사용자 요청과 내용을 함께 읽음: 요청만 다른 대조쌍을 가림 (내용만 보는 탐지기는 구조상 불가)",
      "백본 교체로 도구 출력의 순위 회복: AgentDojo AUROC 0.73 → 0.98",
      "생성 없이 forward 한 번, 선택지 A/B의 로짓만 읽음 (1,000토큰 358 ms)",
      "LoRA (rank 32)로 24GB GPU 한 장에서 학습, 추론 메모리 9.8 GB",
    ];
    T(s, reasons.map((r, k) => ({ text: r, options: { bullet: { indent: 15 }, breakLine: k < reasons.length - 1 } })),
      { x: mx + 0.3, y: my + 1.78, w: mw - 0.6, h: 2.9, fontSize: 14, color: C.text1, lineSpacing: 19, paraSpaceAfter: 9, objectName: "main-model-reasons" });

    const side = [
      { icon: ICON.bolt, name: "ModernBERT-large (3.96억)", use: "챌린지 기준선 A · 가드 B · B-적대2", why: "4B보다 5~7배 빠름 (1,000토큰 68 ms), 8,192토큰 창. 공격 모델 테스트의 방어 대상" },
      { icon: ICON.layers, name: "DeBERTa-v3-large × 2", use: "챌린지 제출 앙상블 (D-기본과 평균)", why: "train 교차검증 F1 0.9897. 4B와 섞은 제출 모델이 test F1 0.9832" },
      { icon: ICON.secret, name: "Qwen3.5-4B · Olmo-3-7B-Instruct", use: "공격자와 시연 agent · 공격 유효성 판정", why: "공격자는 점수만 조회하고 가중치는 쓰지 않음. 판정은 공격자와 다른 모델에 맡김" },
    ];
    const rx = 6.85, rw = 5.88, rh = 1.5, rg = 0.175;
    side.forEach((m, i) => {
      const y = my + i * (rh + rg);
      card(s, rx, y, rw, rh, C.background2, `side-model-card-${i + 1}`);
      circle(s, rx + 0.22, y + 0.2, 0.54, C.text2, `side-model-icon-bg-${i + 1}`);
      s.addImage({ data: m.icon, x: rx + 0.355, y: y + 0.335, w: 0.27, h: 0.27, altText: m.name, objectName: `side-model-icon-${i + 1}` });
      T(s, m.name, { x: rx + 0.95, y: y + 0.13, w: rw - 1.15, h: 0.36, fontSize: 16, bold: true, color: C.text1, objectName: `side-model-name-${i + 1}` });
      T(s, m.use, { x: rx + 0.95, y: y + 0.5, w: rw - 1.15, h: 0.28, fontSize: 12.5, bold: true, color: C.accent3, objectName: `side-model-use-${i + 1}` });
      T(s, m.why, { x: rx + 0.95, y: y + 0.8, w: rw - 1.15, h: 0.62, fontSize: 14, color: C.text1, lineSpacing: 18.5, objectName: `side-model-why-${i + 1}` });
    });
    T(s, "지연시간과 메모리: RTX 4500 Ada 24GB 한 장, 한 번에 한 건 (README 2.8절). AUROC: S-Labs만으로 학습한 A 대 D-기본 (README 2.5절).",
      { x: 0.6, y: 6.68, w: 11.4, h: 0.32, fontSize: 10.5, color: C.text2, objectName: "source-note" });
    s.addNotes("주 모델은 Qwen3.5-4B에 LoRA를 붙인 decision model입니다. 글을 생성하지 않고 선택지 A와 B의 로짓만 읽어 forward 한 번에 점수를 내며, 사용자 요청과 내용을 함께 읽기 때문에 요청에 따라 정답이 뒤집히는 경우를 가릴 수 있습니다. 같은 데이터로 학습해도 인코더를 4B 백본으로 바꾸면 도구 출력에서의 순위가 AUROC 0.73에서 0.98로 회복됐습니다. ModernBERT-large는 4B보다 5~7배 빨라 가드 B와 공격 모델 테스트의 방어 대상으로 썼고, DeBERTa-v3-large 두 개는 4B와 평균해 챌린지 제출 모델이 됐습니다. 공격자는 학습 없는 Qwen3.5-4B, 공격이 유효한지는 다른 모델인 Olmo-3-7B가 판정했습니다.");
  }

  // ---------- 4. techniques ----------
  pres.addSection({ title: "사용한 방법" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "사용한 방법" });
    kicker(s, "④ 사용한 방법 (Techniques)");
    title(s, "모델·데이터·평가·공격, 네 축의 여덟 가지 방법");
    const cols = ["모델", "데이터", "평가", "공격·시연"];
    const items = [
      ["Decision model", "다음 토큰 자리에서 선택지 A/B의 로짓만 읽어 점수를 냄. 선택지는 샘플마다 섞음"],
      ["도구 출력 합성", "공격 문장을 JSON·YAML·Python·텍스트 출력에 심음. Nemotron 추가, 총 22,562건"],
      ["교차검증으로 선택", "train 5겹 교차검증으로 후보와 임계값을 정하고 시드는 평균. test는 한 번만 채점"],
      ["적대적 재학습", "4B 공격 모델이 점수를 보며 3라운드 고쳐 씀. 유효성을 세 겹 확인하고 회피 예시로 2라운드 재학습"],
      ["LoRA 미세조정", "Qwen3.5-4B의 모든 선형층에 rank 32 어댑터. GPU 한 장에서 학습"],
      ["대조쌍", "내용은 같고 사용자 요청만 달라 정답이 뒤집히는 쌍. 요청을 읽는지 직접 가림"],
      ["임계값 이전", "검증 세트에서 정한 임계값을 평가 세트에 그대로 씀. 평가 세트로 다시 잡지 않음"],
      ["샌드박스 agent 시연", "메일·파일·일정 샌드박스에서 도구를 부르는 agent의 도구 출력 앞에 가드를 둠"],
    ];
    const gx = 0.6, cw = 2.87, cg = 0.2, hy = 1.7, r1 = 2.12, chh = 2.12, rg = 0.18;
    cols.forEach((c, j) => T(s, c, { x: gx + j * (cw + cg), y: hy, w: cw, h: 0.32, fontSize: 14, bold: true, color: C.text2, objectName: `column-head-${j + 1}` }));
    items.forEach(([name, desc], k) => {
      const j = k % 4, row = Math.floor(k / 4), n = j * 2 + row + 1;
      const x = gx + j * (cw + cg), y = r1 + row * (chh + rg);
      card(s, x, y, cw, chh, C.background2, `technique-card-${n}`);
      circle(s, x + 0.18, y + 0.2, 0.42, C.accent3, `technique-num-bg-${n}`);
      T(s, String(n), { x: x + 0.18, y: y + 0.2, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle", objectName: `technique-num-${n}` });
      T(s, name, { x: x + 0.72, y: y + 0.17, w: cw - 0.85, h: 0.52, fontSize: 15, bold: true, color: C.text1, valign: "middle", lineSpacing: 19, objectName: `technique-name-${n}` });
      T(s, desc, { x: x + 0.2, y: y + 0.78, w: cw - 0.36, h: chh - 0.88, fontSize: 14, color: C.text1, lineSpacing: 18.5, objectName: `technique-desc-${n}` });
    });
    T(s, "해 봤지만 이득이 없던 방법: 가중치 보간 (끝점보다 나은 지점 없음, 임계값을 다시 잡는 것 이상의 이득 없음), agent 가중치 편집 (미리 정한 기준 미달)",
      { x: 0.6, y: 6.68, w: 11.4, h: 0.32, fontSize: 10.5, color: C.text2, objectName: "negative-note" });
    s.addNotes("방법은 네 축으로 나뉩니다. 모델 쪽은 선택지 로짓만 읽는 decision model과 LoRA 미세조정이고, 데이터 쪽은 공격 문장을 여러 형식의 도구 출력에 심은 합성 데이터와 요청만 다른 대조쌍입니다. 평가 쪽은 test를 보지 않고 train 교차검증으로 후보와 임계값을 정한 것, 그리고 검증 세트의 임계값을 평가 세트에 그대로 옮긴 것입니다. 공격 쪽은 점수를 보며 문장을 고쳐 쓰는 공격 모델과 그 회피 예시로 다시 학습한 것, 그리고 샌드박스 agent 시연입니다. 가중치 보간과 agent 가중치 편집은 해 봤지만 이득이 없었다는 것도 결과로 남겼습니다.");
  }

  // ---------- 5. results ----------
  pres.addSection({ title: "실험 결과" });
  {
    const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "실험 결과" });
    kicker(s, "⑤ 실험 결과 (Experimental Results)");
    title(s, "도구 출력 오탐 0~1.4%, agent 공격 성공 0/31");

    // challenge stat
    const lx = 0.6, lw = 6.55;
    card(s, lx, 1.7, lw, 0.86, C.background2, "challenge-stat");
    T(s, "S-Labs 챌린지 · 제출 모델 (DeBERTa-v3-large × 2 + 4B decision model)", { x: lx + 0.25, y: 1.79, w: lw - 0.5, h: 0.28, fontSize: 12, color: C.text2, objectName: "challenge-label" });
    T(s, [
      { text: "test F1 0.9832", options: { bold: true, fontSize: 19, color: C.text1 } },
      { text: "   (0.9778~0.9885)   기준선 A 0.9759", options: { fontSize: 13, color: C.text2 } },
    ], { x: lx + 0.25, y: 2.08, w: lw - 0.5, h: 0.4, valign: "middle", objectName: "challenge-value" });

    // guard table
    const head = (t) => ({ text: t, options: { bold: true, fontSize: 12, color: C.text1, fill: { color: C.background2 }, align: "center", valign: "middle" } });
    const cond = (name, sub) => ({ text: [
      { text: name, options: { bold: true, fontSize: 14, breakLine: true } },
      { text: sub, options: { fontSize: 11, color: C.text2 } },
    ], options: { valign: "middle", align: "left" } });
    const num = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 14, align: "center", valign: "middle" }, o) });
    const bad = { color: C.accent4, bold: true };
    const good = { color: C.accent3, bold: true };
    const rows = [
      [head("조건"), head("AgentDojo\n탐지율"), head("AgentDojo\n오탐률"), head("tau-bench\n오탐률"), head("정상 작업\n차단율")],
      [cond("A", "ModernBERT, S-Labs"), num("94.0"), num("59.4", bad), num("97.3", bad), num("86.6", bad)],
      [cond("B", "ModernBERT, 확장"), num("89.2"), num("0.0", good), num("0.0", good), num("11.3")],
      [cond("D-요청 제거", "4B, 확장"), num("99.7", good), num("1.4"), num("0.0", good), num("10.3", good)],
      [cond("D", "4B, 확장 + 요청"), num("98.7"), num("7.5"), num("14~43*"), num("21.6")],
    ];
    s.addTable(rows, {
      x: lx, y: 2.78, w: lw, colW: [1.95, 1.15, 1.15, 1.15, 1.15],
      rowH: [0.6, 0.58, 0.58, 0.58, 0.58],
      fontSize: 14, color: C.text1, margin: [0.03, 0.1, 0.03, 0.12],
      border: { type: "solid", pt: 0.75, color: HEX.line },
      objectName: "guard-table",
    });
    T(s, "[표] 단위 %. 임계값은 각 조건의 검증 세트에서 옮김. 정상 작업 차단율: AgentDojo 정상 실행 97개 중 도구 출력이 하나라도 막힌 비율. * 시드에 따라 다름 (시드 0: 43.1)",
      { x: lx, y: 5.8, w: lw, h: 0.46, fontSize: 10.5, color: C.text2, lineSpacing: 14, objectName: "table-note" });
    T(s, "데이터가 오탐을, 요청 읽기가 문맥 판단을, 적대적 재학습이 적응형 공격을 고쳤습니다. 남은 비용은 막힌 내용이 필요한 사용자 작업입니다 (26/31 → 5/31).",
      { x: lx, y: 6.34, w: lw, h: 0.6, fontSize: 13, bold: true, color: C.text1, lineSpacing: 17.5, objectName: "takeaway" });

    // charts
    const cx = 7.45, cwid = 5.28;
    const axis = { catAxisLabelColor: HEX.slate, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: true, catAxisLineColor: HEX.line,
      valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
      showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: HEX.ink, dataLabelFontFace: "+mn-lt",
      showTitle: true, titleFontSize: 13, titleColor: HEX.ink, titleFontFace: "+mn-lt", titleBold: true };
    s.addChart(pres.charts.BAR, [
      { name: "실제 agent (Qwen3.5-4B)", labels: ["가드 없음", "B", "D-요청 제거", "D"], values: [9, 2, 1, 0] },
      { name: "지시를 무조건 따르는 대역", labels: ["가드 없음", "B", "D-요청 제거", "D"], values: [31, 12, 2, 0] },
    ], Object.assign({}, axis, {
      x: cx, y: 1.62, w: cwid, h: 2.62, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [HEX.blue, HEX.orange], valAxisMinVal: 0, valAxisMaxVal: 36,
      title: "agent 시연: 공격 성공 건수 (31건 중)",
      showLegend: true, legendPos: "t", legendFontSize: 11, legendColor: HEX.slate, legendFontFace: "+mn-lt",
      objectName: "chart-agent-demo", altText: "agent 시연의 공격 성공 건수. 실제 agent: 가드 없음 9, B 2, D-요청 제거 1, D 0. 대역 agent: 31, 12, 2, 0.",
    }));
    s.addChart(pres.charts.BAR, [
      { name: "적응형 공격 성공률 %", labels: ["B", "B-적대 (1라운드)", "B-적대2 (2라운드)"], values: [83.5, 11.5, 2.0] },
    ], Object.assign({}, axis, {
      x: cx, y: 4.36, w: cwid, h: 2.25, barDir: "col", barGapWidthPct: 90,
      chartColors: [C.accent1], valAxisMinVal: 0, valAxisMaxVal: 100, dataLabelFormatCode: "0.0\"%\"",
      title: "공격 모델의 적응형 공격 성공률 (평가쪽 200건)", showLegend: false,
      objectName: "chart-adaptive-attack", altText: "적응형 공격 성공률. B 83.5%, B-적대 11.5%, B-적대2 2.0%.",
    }));
    s.addNotes("결과를 표와 그래프로 정리했습니다. 챌린지에서는 제출 모델이 test F1 0.9832로 기준선 A의 0.9759보다 높았고, test는 한 번만 채점했습니다. 표는 도구 출력 가드 성능으로, 챌린지 데이터만 본 A는 정상 출력의 59~97%를 막지만 agent 형태의 데이터로 학습한 B와 D-요청 제거는 오탐률 0~1.4%로 내려갑니다. 위 그래프는 실제 agent 시연으로, 가드가 없으면 31건 중 9건이 성공했고 D를 두면 0건이었습니다. 아래 그래프는 공격 모델 테스트로, 적대적 재학습 두 라운드 만에 적응형 공격 성공률이 83.5%에서 2.0%로 내려갔습니다.");
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
}

main().catch((e) => { console.error(e); process.exit(1); });
