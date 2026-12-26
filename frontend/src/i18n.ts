import type { Finding, PrintPreset } from "./types";

export type Lang = "ja" | "en" | "vi";

export const LANG_STORAGE_KEY = "textchecker_lang";

export function loadInitialLang(): Lang {
  try {
    const saved = window.localStorage.getItem(LANG_STORAGE_KEY);
    if (saved === "ja" || saved === "en" || saved === "vi") return saved;
  } catch {
    // ignore
  }
  return "ja";
}

export function saveLang(lang: Lang): void {
  try {
    window.localStorage.setItem(LANG_STORAGE_KEY, lang);
  } catch {
    // ignore
  }
}

export interface Messages {
  appTitle: string;
  dropTitle: string;
  dropSub: string;
  selectFile: string;
  loadSample: string;
  uploadFailed: string;
  presetSection: string;
  customTag: string;
  overwriteSave: string;
  addNew: string;
  resetDefault: string;
  deleteBtn: string;
  presetPlaceholder: string;
  addBtn: string;
  presetUpdated: (name: string) => string;
  presetAdded: (name: string) => string;
  presetReset: (name: string) => string;
  presetDeleted: (name: string) => string;
  paramsSection: string;
  minLineTitle: string;
  minKnockoutTitle: string;
  gainTitle: string;
  bleedTitle: string;
  vertical: string;
  horizontal: string;
  negSection: (count: number) => string;
  negEndMode: string;
  negAddBox: string;
  negAutoDetect: string;
  negAutoDetectFound: (count: number) => string;
  negAutoDetectNone: string;
  negHint: string;
  negNone: string;
  negLabel: (idx: number) => string;
  runningBanner: string;
  cancelBtn: string;
  cancellingNote: string;
  cancelledNote: string;
  runBtn: string;
  resultNone: string;
  resultSummary: (ng: number, warn: number) => string;
  fitView: string;
  modeBefore: string;
  modeAfter: string;
  modeDiff: string;
  modeSplit: string;
  rightSide: string;
  splitAfterShort: string;
  splitDiffShort: string;
  badgeOverview: string;
  badgeExact: string;
  computing: string;
  pageLabel: string;
  emptyStage: string;
  splitBadgeLeft: string;
  splitBadgeRightAfter: string;
  splitBadgeRightDiff: string;
  statusHelp: string;
  statusParams: (gv: number, gh: number, lv: number, lh: number) => string;
  dataInfoSection: string;
  fileLabel: string;
  formatLabel: string;
  sizeLabel: string;
  pathCountLabel: string;
  filterSection: string;
  filterNg: (count: number) => string;
  filterWarn: (count: number) => string;
  findingsSection: (count: number) => string;
  pdfReport: string;
  prevFinding: string;
  nextFinding: string;
  emptyFindingsLoaded: string;
  emptyFindingsIdle: string;
  sevNg: string;
  sevWarn: string;
  sevReview: string;
  sevInfo: string;
  rulerBtn: string;
  rulerClear: string;
  rulerHint: string;
  rulerReadout: (dist: string, dx: string, dy: string) => string;
  plateBarLabel: string;
  plateAll: string;
  plateSolo: string;
  plateSoloTip: string;
  plateColorMode: string;
  plateMonoMode: string;
  channelsTitle: string;
  channelsComposite: string;
  channelsHint: string;
  channelsColView: string;
  channelsColName: string;
  channelsColSim: string;
  channelsSimAllTip: string;
  channelsSimTip: string;
  simTargetCount: (n: number, total: number) => string;
  simTargetNoneAlert: string;
  tileStagePrepare: string;
  tileStageSeparate: string;
  tileStageSimulate: string;
  tileStageRender: string;
  tileDoneBadge: string;
  tileHdDoneBadge: (dpi: number) => string;
  tileOverviewBadge: string;
  tileErrorBadge: string;
  tileRecalcBtn: string;
  tileRecalcTip: string;
  tileBusyBadge: (pct: number, stage: string) => string;
  checkStageExtract: string;
  checkStageSimulate: string;
  checkStageOcr: string;
  checkProgressLabel: (pct: number, done: number, total: number, stage: string) => string;
  checkDoneBadge: (ng: number, warn: number) => string;
  spotBadge: string;
  separatingBanner: string;
  // 見当ズレ（版ズレ）シミュレーター専用
  appTabPrintSim: string;
  appTabRegistration: string;
  regSectionTitle: string;
  regMaxShiftLabel: string;
  regToleranceHint: string;
  regRandomizeBtn: string;
  regResetBtn: string;
  regPlatesTitle: string;
  regPlatesHint: string;
  regPinTip: string;
  regPinnedTip: string;
  regWhiteGapSection: string;
  regHighlightToggle: string;
  regMinGapLabel: string;
  regAnalyzeBtn: string;
  regAnalyzingBanner: string;
  regNoGapsNote: string;
  regSummaryNote: (ng: number, warn: number) => string;
  regZeroShiftNote: string;
  regModeShifted: string;
  regModeHighlight: string;
  regModeSplit: string;
  regSplitLeft: string;
  regSplitRight: string;
  regStatusSummary: (maxMm: string, activeCount: number) => string;
  regColShift: string;
  regChannelsHint: string;
  regFilterNg: (c: number) => string;
  regFilterWarn: (c: number) => string;
  regEmptyFindingsLoaded: string;
  regStaleHint: string;
}

const MESSAGES: Record<Lang, Messages> = {
  ja: {
    appTitle: "印刷結果シミュレーター",
    dropTitle: "PDF / .ai をドラッグ＆ドロップ",
    dropSub: "正規化PDF(PackEdge)・PDF互換あり.ai対応",
    selectFile: "ファイルを選択",
    loadSample: "サンプル読込",
    uploadFailed: "ファイルの読み込みに失敗しました。",
    presetSection: "印刷方式プリセット",
    customTag: "(カスタム)",
    overwriteSave: "上書き保存",
    addNew: "新規追加",
    resetDefault: "初期化",
    deleteBtn: "削除",
    presetPlaceholder: "例: 自社UVフレキソ",
    addBtn: "追加",
    presetUpdated: (n) => `プリセット「${n}」を更新しました。`,
    presetAdded: (n) => `プリセット「${n}」を追加しました。`,
    presetReset: (n) => `「${n}」を初期値へ戻しました。`,
    presetDeleted: (n) => `プリセット「${n}」を削除しました。`,
    paramsSection: "印刷条件（mm）",
    minLineTitle: "最小再現線幅（これ未満で欠落・カスレ）",
    minKnockoutTitle: "最小再現抜き幅（白抜き文字が埋まる基準）",
    gainTitle: "印刷太り・滲み量（片側）",
    bleedTitle: "滲みの強さ（角丸まり）",
    vertical: "縦",
    horizontal: "横",
    negSection: (c) => `白抜き（ネガ）領域 (${c})`,
    negEndMode: "枠指定を終了",
    negAddBox: "＋ 枠を追加",
    negAutoDetect: "自動検出",
    negAutoDetectFound: (c) => `白抜き部分の候補を ${c} 箇所検出して追加しました。`,
    negAutoDetectNone: "白抜き文字の候補領域は見つかりませんでした（必要時は「＋ 枠を追加」で手動指定できます）。",
    negHint: "プレビュー上をドラッグして白抜き文字の範囲を囲んでください",
    negNone: "指定なし（すべてポジ文字として判定）",
    negLabel: (i) => `白抜き #${i}`,
    runningBanner: "2400 dpi シミュレーション＆OCR比較中...",
    cancelBtn: "処理をキャンセル",
    cancellingNote: "キャンセルしています...",
    cancelledNote: "シミュレーションをキャンセルしました。",
    runBtn: "シミュレーション判定を実行",
    resultNone: "問題箇所は検出されませんでした（印刷可能）。",
    resultSummary: (ng, warn) => `検出完了: NG ${ng}件 / 品質注意 ${warn}件`,
    fitView: "全体表示",
    modeBefore: "元データ",
    modeAfter: "印刷シミュレーション",
    modeDiff: "差分 (青=欠落/赤=潰れ)",
    modeSplit: "Before/After 比較",
    rightSide: "右側:",
    splitAfterShort: "印刷結果",
    splitDiffShort: "差分",
    badgeOverview: "広域概略（拡大で2400dpi精密表示）",
    badgeExact: "2400dpi 固定精密表示",
    computing: "計算中...",
    pageLabel: "ページ:",
    emptyStage: "左側のエリアから製版データ（PDF / .ai）を読み込むか、「サンプル読込」を押してください。",
    splitBadgeLeft: "元データ (Before)",
    splitBadgeRightAfter: "印刷シミュレーション (After)",
    splitBadgeRightDiff: "差分 (青=欠落 / 赤=潰れ)",
    statusHelp: "ホイール: カーソル中心ズーム ／ ドラッグ: 画面移動 ／ 右一覧クリック: 該当箇所へ自動ズーム",
    statusParams: (gv, gh, lv, lh) => `太り: 縦${gv} / 横${gh}mm ・ 最小線幅: 縦${lv} / 横${lh}mm`,
    dataInfoSection: "データ情報",
    fileLabel: "ファイル",
    formatLabel: "形式",
    sizeLabel: "サイズ",
    pathCountLabel: "パス数",
    filterSection: "表示フィルタ",
    filterNg: (c) => `NG：印刷不可・OCR誤読 (${c})`,
    filterWarn: (c) => `品質注意：画線分断・白抜き穴潰れ (${c})`,
    findingsSection: (c) => `検出一覧 (${c})`,
    pdfReport: "PDFレポート",
    prevFinding: "◀ 前の指摘",
    nextFinding: "次の指摘 ▶",
    emptyFindingsLoaded: "左の「シミュレーション判定を実行」を押すと、印刷で壊れる箇所だけを抽出します。",
    emptyFindingsIdle: "データを読み込んでください。",
    sevNg: "NG",
    sevWarn: "品質注意",
    sevReview: "要確認",
    sevInfo: "情報",
    rulerBtn: "定規 (mm)",
    rulerClear: "クリア",
    rulerHint: "ドラッグで2点間の実寸を計測（Shift押下で水平・垂直固定）",
    rulerReadout: (d, dx, dy) => `実寸: ${d} mm（横 ${dx} / 縦 ${dy} mm）`,
    plateBarLabel: "版別表示:",
    plateAll: "全版",
    plateSolo: "単",
    plateSoloTip: "この版だけを単版表示（再クリックで全版へ戻す）",
    plateColorMode: "カラー",
    plateMonoMode: "モノクロ",
    channelsTitle: "チャンネル",
    channelsComposite: "合成（全版）",
    channelsHint: "行クリック: 単版 ／ 👁: 表示切替 ／ 右チェック: 印刷シミュ・自動判定の対象版",
    channelsColView: "表示",
    channelsColName: "版名（クリックで単版）",
    channelsColSim: "シミュ",
    channelsSimAllTip: "全版のシミュレーション対象を一括ON/OFF",
    channelsSimTip: "この版に印刷シミュレーション（太り・カスレ）と自動判定を適用",
    simTargetCount: (n, total) => `シミュ対象: ${n} / ${total}版`,
    simTargetNoneAlert: "シミュレーション対象の色版が選択されていません。右のチャンネル欄「シミュ」にチェックを入れてください。",
    tileStagePrepare: "準備中",
    tileStageSeparate: "分版中",
    tileStageSimulate: "シミュ計算中",
    tileStageRender: "画像描画中",
    tileDoneBadge: "✓ 表示完了 100%",
    tileHdDoneBadge: (dpi) =>
      dpi >= 2400
        ? "✓ 高精細 2400dpi"
        : dpi >= 1200
          ? "✓ 高精細 1200dpi"
          : "✓ 高精細 600dpi",
    tileOverviewBadge: "全体表示（拡大・再計算で高精細化）",
    tileErrorBadge: "⚠ 表示読込失敗",
    tileRecalcBtn: "↻ 表示を再計算",
    tileRecalcTip: "現在の表示範囲を高精細で強制的に再計算・再描画します",
    tileBusyBadge: (pct, stage) => `計算中 ${pct}%（${stage}）`,
    checkStageExtract: "文字領域抽出",
    checkStageSimulate: "物理シミュ比較",
    checkStageOcr: "OCR判読確認",
    checkProgressLabel: (pct, done, total, stage) =>
      total > 0 ? `判定中 ${pct}%（${done}/${total}行・${stage}）` : `判定中 ${pct}%（${stage}）`,
    checkDoneBadge: (ng, warn) => `✓ 判定完了 100%（NG ${ng} / 注意 ${warn}）`,
    spotBadge: "特色",
    separatingBanner: "全チャンネル（CMYK・特色）を一括分版して読み込んでいます...",
    appTabPrintSim: "印刷シミュ",
    appTabRegistration: "見当ズレ",
    regSectionTitle: "見当ズレ（版ズレ）設定",
    regMaxShiftLabel: "最大ズレ量（ランダム上限）",
    regToleranceHint: "目安: オフセット 0.10mm / グラビア・フレキソ 0.20〜0.30mm / 段ボール 0.50〜1.00mm",
    regRandomizeBtn: "🎲 ランダムズレを生成",
    regResetBtn: "0mm リセット",
    regPlatesTitle: "版ごとのズレ量（mm）",
    regPlatesHint: "📌 で基準版を固定（ランダム時に動かさない）",
    regPinTip: "この版を固定する（ランダム生成時に動かさない）",
    regPinnedTip: "固定中（クリックで解除）",
    regWhiteGapSection: "白フチ（隙間・トラッピング不足）",
    regHighlightToggle: "白フチをネオン色（ピンク/橙）で強調表示",
    regMinGapLabel: "検出最小幅",
    regAnalyzeBtn: "白フチ（隙間）を自動検出",
    regAnalyzingBanner: "白フチ（版ズレ隙間）を高速検出中...",
    regNoGapsNote: "白フチ（版ズレによる隙間）は検出されませんでした。",
    regSummaryNote: (ng, warn) => `白フチ検出完了: 重大(NG) ${ng}件 / 注意 ${warn}件`,
    regZeroShiftNote: "各版のズレ量が 0mm です。「ランダムズレを生成」または数値を入力してください。",
    regModeShifted: "版ズレ表示",
    regModeHighlight: "版ズレ＋白フチ強調",
    regModeSplit: "ズレ前/後 比較",
    regSplitLeft: "ズレなし (0mm)",
    regSplitRight: "見当ズレ適用後",
    regStatusSummary: (maxMm, activeCount) => `見当ズレ最大: ${maxMm}mm ・ ズレ適用版: ${activeCount}版`,
    regColShift: "ズレ量",
    regChannelsHint: "行クリック: 単版 ／ 👁: 表示切替 ／ 右列: 各版のズレ量（mm）",
    regFilterNg: (c) => `NG：白フチ発生 ≥0.10mm (${c})`,
    regFilterWarn: (c) => `品質注意：微小白フチ <0.10mm (${c})`,
    regEmptyFindingsLoaded: "左の「ランダムズレを生成」または「白フチを自動検出」を押すと、版ズレによる隙間を一覧表示します。",
    regStaleHint: "ズレ量が変更されました。最新の白フチを確認するには再検出してください。",
  },
  en: {
    appTitle: "Print Result Simulator",
    dropTitle: "Drag & Drop PDF / .ai",
    dropSub: "Supports Normalized PDF (PackEdge) & PDF-compatible .ai",
    selectFile: "Select File",
    loadSample: "Load Sample",
    uploadFailed: "Failed to load file.",
    presetSection: "Print Process Presets",
    customTag: "(Custom)",
    overwriteSave: "Save",
    addNew: "Add New",
    resetDefault: "Reset",
    deleteBtn: "Delete",
    presetPlaceholder: "e.g. Custom UV Flexo",
    addBtn: "Add",
    presetUpdated: (n) => `Preset "${n}" updated.`,
    presetAdded: (n) => `Preset "${n}" added.`,
    presetReset: (n) => `Preset "${n}" reset to defaults.`,
    presetDeleted: (n) => `Preset "${n}" deleted.`,
    paramsSection: "Print Conditions (mm)",
    minLineTitle: "Min Reproducible Line Width (dropout below)",
    minKnockoutTitle: "Min Reproducible Knockout Width (fills below)",
    gainTitle: "Ink Gain / Spread (per side)",
    bleedTitle: "Bleed Strength (corner rounding)",
    vertical: "V",
    horizontal: "H",
    negSection: (c) => `Knockout (Negative) Areas (${c})`,
    negEndMode: "Finish Drawing",
    negAddBox: "+ Add Area",
    negAutoDetect: "Auto Detect",
    negAutoDetectFound: (c) => `Auto-detected and added ${c} knockout area(s).`,
    negAutoDetectNone: "No knockout text areas found (you can still draw one manually).",
    negHint: "Drag on the preview to enclose knockout (white) text.",
    negNone: "None (all text simulated as positive ink)",
    negLabel: (i) => `Knockout #${i}`,
    runningBanner: "Running 2400 dpi simulation & OCR check...",
    cancelBtn: "Cancel",
    cancellingNote: "Cancelling...",
    cancelledNote: "Simulation cancelled.",
    runBtn: "Run Print Simulation",
    resultNone: "No printability issues detected (Printable).",
    resultSummary: (ng, warn) => `Completed: ${ng} NG / ${warn} Quality Warn`,
    fitView: "Fit",
    modeBefore: "Original",
    modeAfter: "Print Simulation",
    modeDiff: "Diff (Blue=Dropout / Red=Fill)",
    modeSplit: "Before / After Split",
    rightSide: "Right:",
    splitAfterShort: "Simulated",
    splitDiffShort: "Diff",
    badgeOverview: "Wide Overview (Zoom in for 2400dpi)",
    badgeExact: "2400dpi Fixed Precision",
    computing: "Rendering...",
    pageLabel: "Page:",
    emptyStage: "Drop a prepress PDF / .ai file on the left, or click 'Load Sample'.",
    splitBadgeLeft: "Original (Before)",
    splitBadgeRightAfter: "Print Simulation (After)",
    splitBadgeRightDiff: "Diff (Blue=Dropout / Red=Fill)",
    statusHelp: "Wheel: Zoom at cursor | Drag: Pan | Click list: Auto-zoom to issue",
    statusParams: (gv, gh, lv, lh) => `Gain: V ${gv} / H ${gh}mm · Min Line: V ${lv} / H ${lh}mm`,
    dataInfoSection: "Document Info",
    fileLabel: "File",
    formatLabel: "Format",
    sizeLabel: "Size",
    pathCountLabel: "Paths",
    filterSection: "Display Filter",
    filterNg: (c) => `NG: Unreadable / OCR Error (${c})`,
    filterWarn: (c) => `Quality Warn: Breakup / Clogging (${c})`,
    findingsSection: (c) => `Detected Issues (${c})`,
    pdfReport: "PDF Report",
    prevFinding: "◀ Prev",
    nextFinding: "Next ▶",
    emptyFindingsLoaded: "Click 'Run Print Simulation' on the left to detect broken or clogged text.",
    emptyFindingsIdle: "Load a file to begin.",
    sevNg: "NG",
    sevWarn: "Quality Warn",
    sevReview: "Review",
    sevInfo: "Info",
    rulerBtn: "Ruler (mm)",
    rulerClear: "Clear",
    rulerHint: "Drag to measure real distance in mm (hold Shift for H/V snap)",
    rulerReadout: (d, dx, dy) => `Dist: ${d} mm (W ${dx} / H ${dy} mm)`,
    plateBarLabel: "Plates:",
    plateAll: "All",
    plateSolo: "Solo",
    plateSoloTip: "Solo this plate (click again to show all)",
    plateColorMode: "Color",
    plateMonoMode: "Mono",
    channelsTitle: "Channels",
    channelsComposite: "Composite (All)",
    channelsHint: "Click row: Solo | 👁: View | Right box: Print Sim & Auto-Check target",
    channelsColView: "View",
    channelsColName: "Plate (click to solo)",
    channelsColSim: "Sim",
    channelsSimAllTip: "Toggle print simulation target for all plates",
    channelsSimTip: "Apply print simulation (gain/haze) and auto-check to this plate",
    simTargetCount: (n, total) => `Sim target: ${n}/${total} plates`,
    simTargetNoneAlert: "No target plates selected for simulation. Check at least one plate under 'Sim' in the Channels panel.",
    tileStagePrepare: "Preparing",
    tileStageSeparate: "Separating",
    tileStageSimulate: "Simulating",
    tileStageRender: "Rendering",
    tileDoneBadge: "✓ Ready 100%",
    tileHdDoneBadge: (dpi) => `✓ HD Ready ${dpi}dpi`,
    tileOverviewBadge: "Overview (Zoom or Recalc for HD)",
    tileErrorBadge: "⚠ Render Failed",
    tileRecalcBtn: "↻ Recalculate",
    tileRecalcTip: "Force HD recalculation & re-render of the current viewport",
    tileBusyBadge: (pct, stage) => `Computing ${pct}% (${stage})`,
    checkStageExtract: "Extracting text",
    checkStageSimulate: "Simulating",
    checkStageOcr: "OCR check",
    checkProgressLabel: (pct, done, total, stage) =>
      total > 0 ? `Checking ${pct}% (${done}/${total} lines · ${stage})` : `Checking ${pct}% (${stage})`,
    checkDoneBadge: (ng, warn) => `✓ Done 100% (NG ${ng} / Warn ${warn})`,
    spotBadge: "Spot",
    separatingBanner: "Separating all CMYK & Spot channels upfront...",
    appTabPrintSim: "Print Sim",
    appTabRegistration: "Registration",
    regSectionTitle: "Registration Misalignment",
    regMaxShiftLabel: "Max Shift Amount (Random Limit)",
    regToleranceHint: "Guide: Offset 0.10mm / Gravure & Flexo 0.20–0.30mm / Corrugated 0.50–1.00mm",
    regRandomizeBtn: "🎲 Randomize Shifts",
    regResetBtn: "Reset 0mm",
    regPlatesTitle: "Per-Plate Shift (mm)",
    regPlatesHint: "Click 📌 to lock a reference plate during randomize",
    regPinTip: "Lock this plate (keep fixed on randomize)",
    regPinnedTip: "Locked (click to unlock)",
    regWhiteGapSection: "White Gap (Trapping Shortage)",
    regHighlightToggle: "Highlight white gaps in neon magenta/orange",
    regMinGapLabel: "Min gap width",
    regAnalyzeBtn: "Detect White Gaps",
    regAnalyzingBanner: "Detecting white gaps (misregistration)...",
    regNoGapsNote: "No white gaps (trapping shortage) detected.",
    regSummaryNote: (ng, warn) => `White gaps detected: ${ng} NG / ${warn} Warn`,
    regZeroShiftNote: "All plate shifts are 0mm. Click 'Randomize Shifts' or enter values.",
    regModeShifted: "Shifted",
    regModeHighlight: "Shifted + Gap Highlight",
    regModeSplit: "Before / After Split",
    regSplitLeft: "Aligned (0mm)",
    regSplitRight: "Misregistered",
    regStatusSummary: (maxMm, activeCount) => `Max Shift: ${maxMm}mm · Shifted Plates: ${activeCount}`,
    regColShift: "Shift",
    regChannelsHint: "Click row: Solo | 👁: View | Right col: Current shift (mm)",
    regFilterNg: (c) => `NG: White Gap ≥0.10mm (${c})`,
    regFilterWarn: (c) => `Quality Warn: Minor Gap <0.10mm (${c})`,
    regEmptyFindingsLoaded: "Click 'Randomize Shifts' or 'Detect White Gaps' on the left to inspect registration gaps.",
    regStaleHint: "Shifts changed. Re-run detection to refresh white-gap highlights.",
  },
  vi: {
    appTitle: "Mô phỏng Kết quả In",
    dropTitle: "Kéo thả tệp PDF / .ai vào đây",
    dropSub: "Hỗ trợ PDF chuẩn hóa (PackEdge) & .ai tương thích PDF",
    selectFile: "Chọn tệp",
    loadSample: "Tải mẫu thử",
    uploadFailed: "Không thể tải tệp.",
    presetSection: "Mẫu điều kiện in (Preset)",
    customTag: "(Tùy chỉnh)",
    overwriteSave: "Lưu đè",
    addNew: "Thêm mới",
    resetDefault: "Đặt lại",
    deleteBtn: "Xóa",
    presetPlaceholder: "VD: Flexo UV công ty",
    addBtn: "Thêm",
    presetUpdated: (n) => `Đã cập nhật mẫu "${n}".`,
    presetAdded: (n) => `Đã thêm mẫu "${n}".`,
    presetReset: (n) => `Đã đặt lại "${n}" về mặc định.`,
    presetDeleted: (n) => `Đã xóa mẫu "${n}".`,
    paramsSection: "Thông số in (mm)",
    minLineTitle: "Độ rộng nét tối thiểu (nhỏ hơn sẽ mất nét/mờ)",
    minKnockoutTitle: "Độ rộng chữ âm bản tối thiểu (nhỏ hơn sẽ bít)",
    gainTitle: "Độ phình mực / lem mực (mỗi bên)",
    bleedTitle: "Cường độ lem mực (bo tròn góc)",
    vertical: "Dọc",
    horizontal: "Ngang",
    negSection: (c) => `Vùng chữ âm bản / chữ trắng (${c})`,
    negEndMode: "Kết thúc vẽ khung",
    negAddBox: "+ Thêm vùng",
    negAutoDetect: "Tự động tìm",
    negAutoDetectFound: (c) => `Đã tự động phát hiện và thêm ${c} vùng chữ âm bản.`,
    negAutoDetectNone: "Không tìm thấy vùng chữ âm bản (bạn vẫn có thể khoanh thủ công).",
    negHint: "Kéo chuột trên bản xem trước để khoanh vùng chữ âm bản (chữ trắng).",
    negNone: "Không có (mô phỏng toàn bộ là chữ dương bản)",
    negLabel: (i) => `Âm bản #${i}`,
    runningBanner: "Đang mô phỏng 2400 dpi & đối chiếu OCR...",
    cancelBtn: "Hủy xử lý",
    cancellingNote: "Đang hủy...",
    cancelledNote: "Đã hủy mô phỏng.",
    runBtn: "Chạy kiểm tra mô phỏng",
    resultNone: "Không phát hiện lỗi in ấn (Đạt chuẩn in).",
    resultSummary: (ng, warn) => `Hoàn tất: ${ng} NG / ${warn} Cảnh báo chất lượng`,
    fitView: "Vừa màn hình",
    modeBefore: "Dữ liệu gốc",
    modeAfter: "Mô phỏng in",
    modeDiff: "Chênh lệch (Xanh=Mất/Đỏ=Bít)",
    modeSplit: "So sánh Trước/Sau",
    rightSide: "Bên phải:",
    splitAfterShort: "Kết quả in",
    splitDiffShort: "Chênh lệch",
    badgeOverview: "Tổng quan (Phóng to để xem 2400dpi)",
    badgeExact: "Độ chính xác cố định 2400dpi",
    computing: "Đang tính...",
    pageLabel: "Trang:",
    emptyStage: "Kéo thả tệp chế bản (PDF / .ai) ở bên trái hoặc bấm 'Tải mẫu thử'.",
    splitBadgeLeft: "Dữ liệu gốc (Before)",
    splitBadgeRightAfter: "Mô phỏng in (After)",
    splitBadgeRightDiff: "Chênh lệch (Xanh=Mất / Đỏ=Bít)",
    statusHelp: "Cuộn chuột: Phóng to/thu nhỏ | Kéo chuột: Di chuyển | Bấm danh sách: Tự động zoom",
    statusParams: (gv, gh, lv, lh) => `Phình mực: Dọc ${gv} / Ngang ${gh}mm · Nét min: Dọc ${lv} / Ngang ${lh}mm`,
    dataInfoSection: "Thông tin tệp",
    fileLabel: "Tệp",
    formatLabel: "Định dạng",
    sizeLabel: "Kích thước",
    pathCountLabel: "Số đường nét",
    filterSection: "Bộ lọc hiển thị",
    filterNg: (c) => `NG: Không đọc được / Lỗi OCR (${c})`,
    filterWarn: (c) => `Cảnh báo chất lượng: Đứt nét / Bít lỗ (${c})`,
    findingsSection: (c) => `Danh sách phát hiện (${c})`,
    pdfReport: "Xuất PDF",
    prevFinding: "◀ Lỗi trước",
    nextFinding: "Lỗi tiếp ▶",
    emptyFindingsLoaded: "Bấm 'Chạy kiểm tra mô phỏng' ở bên trái để tìm các vị trí dễ hỏng khi in.",
    emptyFindingsIdle: "Vui lòng tải dữ liệu trước.",
    sevNg: "NG",
    sevWarn: "Cảnh báo CL",
    sevReview: "Cần xem",
    sevInfo: "Thông tin",
    rulerBtn: "Thước đo (mm)",
    rulerClear: "Xóa",
    rulerHint: "Kéo chuột để đo kích thước thực theo mm (giữ Shift để khóa ngang/dọc)",
    rulerReadout: (d, dx, dy) => `Kích thước: ${d} mm (Ngang ${dx} / Dọc ${dy} mm)`,
    plateBarLabel: "Bản in:",
    plateAll: "Tất cả",
    plateSolo: "Đơn",
    plateSoloTip: "Chỉ hiển thị bản này (bấm lại để hiện tất cả)",
    plateColorMode: "Màu",
    plateMonoMode: "Đơn sắc",
    channelsTitle: "Kênh màu (Channels)",
    channelsComposite: "Tổng hợp (Tất cả)",
    channelsHint: "Bấm dòng: Xem đơn | 👁: Ẩn/Hiện | Ô bên phải: Chọn bản mô phỏng & kiểm tra",
    channelsColView: "Hiện",
    channelsColName: "Bản màu (bấm xem đơn)",
    channelsColSim: "Mô phỏng",
    channelsSimAllTip: "Bật/tắt mô phỏng in cho tất cả bản màu",
    channelsSimTip: "Áp dụng mô phỏng in (phình/mờ nét) và kiểm tra tự động cho bản này",
    simTargetCount: (n, total) => `Bản mô phỏng: ${n}/${total}`,
    simTargetNoneAlert: "Chưa chọn bản màu để mô phỏng. Vui lòng tích chọn ít nhất 1 bản ở cột 'Mô phỏng' bên phải.",
    tileStagePrepare: "Chuẩn bị",
    tileStageSeparate: "Tách bản",
    tileStageSimulate: "Mô phỏng",
    tileStageRender: "Tạo ảnh",
    tileDoneBadge: "✓ Hoàn tất 100%",
    tileHdDoneBadge: (dpi) => `✓ Rõ nét ${dpi}dpi`,
    tileOverviewBadge: "Tổng quan (Phóng to / Tính lại)",
    tileErrorBadge: "⚠ Lỗi hiển thị",
    tileRecalcBtn: "↻ Tính lại",
    tileRecalcTip: "Bắt buộc tính toán và vẽ lại độ nét cao cho vùng đang xem",
    tileBusyBadge: (pct, stage) => `Đang tính ${pct}% (${stage})`,
    checkStageExtract: "Trích xuất chữ",
    checkStageSimulate: "Mô phỏng nét",
    checkStageOcr: "Kiểm tra OCR",
    checkProgressLabel: (pct, done, total, stage) =>
      total > 0 ? `Đang kiểm tra ${pct}% (${done}/${total} dòng · ${stage})` : `Đang kiểm tra ${pct}% (${stage})`,
    checkDoneBadge: (ng, warn) => `✓ Hoàn tất 100% (NG ${ng} / Cảnh báo ${warn})`,
    spotBadge: "Pha",
    separatingBanner: "Đang tách sẵn toàn bộ các kênh màu CMYK & màu pha...",
    appTabPrintSim: "Mô phỏng in",
    appTabRegistration: "Lệch bản in",
    regSectionTitle: "Mô phỏng Lệch bản (Registration)",
    regMaxShiftLabel: "Độ lệch tối đa (giới hạn ngẫu nhiên)",
    regToleranceHint: "Tham khảo: Offset 0.10mm / Ống đồng & Flexo 0.20–0.30mm / Carton 0.50–1.00mm",
    regRandomizeBtn: "🎲 Tạo độ lệch ngẫu nhiên",
    regResetBtn: "Đặt lại 0mm",
    regPlatesTitle: "Độ lệch từng bản màu (mm)",
    regPlatesHint: "Bấm 📌 để cố định bản chuẩn (không dịch chuyển khi random)",
    regPinTip: "Khóa bản màu này khi tạo ngẫu nhiên",
    regPinnedTip: "Đang khóa (bấm để mở)",
    regWhiteGapSection: "Hở viền trắng (Thiếu Trapping)",
    regHighlightToggle: "Tô sáng viền trắng bằng màu nổi (hồng/cam)",
    regMinGapLabel: "Độ rộng hở tối thiểu",
    regAnalyzeBtn: "Tự động tìm viền trắng",
    regAnalyzingBanner: "Đang phân tích viền trắng (lệch bản)...",
    regNoGapsNote: "Không phát hiện viền trắng (hở màu do lệch bản).",
    regSummaryNote: (ng, warn) => `Phát hiện viền trắng: ${ng} NG / ${warn} Cảnh báo`,
    regZeroShiftNote: "Tất cả bản đang ở 0mm. Hãy bấm 'Tạo độ lệch ngẫu nhiên' hoặc nhập số.",
    regModeShifted: "Xem lệch bản",
    regModeHighlight: "Lệch bản + Tô viền trắng",
    regModeSplit: "So sánh Trước/Sau",
    regSplitLeft: "Chưa lệch (0mm)",
    regSplitRight: "Sau khi lệch bản",
    regStatusSummary: (maxMm, activeCount) => `Lệch tối đa: ${maxMm}mm · Số bản lệch: ${activeCount}`,
    regColShift: "Độ lệch",
    regChannelsHint: "Bấm dòng: Xem đơn | 👁: Ẩn/Hiện | Cột phải: Độ lệch hiện tại (mm)",
    regFilterNg: (c) => `NG: Hở viền trắng ≥0.10mm (${c})`,
    regFilterWarn: (c) => `Cảnh báo CL: Hở nhẹ <0.10mm (${c})`,
    regEmptyFindingsLoaded: "Bấm 'Tạo độ lệch ngẫu nhiên' hoặc 'Tự động tìm viền trắng' bên trái để kiểm tra khe hở.",
    regStaleHint: "Độ lệch đã thay đổi. Hãy chạy phát hiện lại để cập nhật vùng viền trắng.",
  },
};

const BUILTIN_PRESET_I18N: Record<string, Record<Lang, { name: string; desc: string }>> = {
  offset: {
    ja: { name: "オフセット", desc: "商業印刷・紙器一般（標準的な高精度再現）" },
    en: { name: "Offset", desc: "Commercial & carton printing (standard high precision)" },
    vi: { name: "In Offset", desc: "In thương mại & hộp giấy (độ chính xác tiêu chuẩn cao)" },
  },
  gravure: {
    ja: { name: "グラビア", desc: "軟包装フィルム（版胴方向の滲みあり）" },
    en: { name: "Gravure", desc: "Flexible packaging film (moderate directional ink spread)" },
    vi: { name: "In Ống đồng (Gravure)", desc: "Bao bì màng mềm (có độ lem mực theo trục in)" },
  },
  flexo: {
    ja: { name: "フレキソ（樹脂版）", desc: "樹脂版・ラベル・フィルム（インキ太り大）" },
    en: { name: "Flexo (Photopolymer)", desc: "Resin plate / labels / film (high dot gain)" },
    vi: { name: "In Flexo (Bản nhựa)", desc: "Bản nhựa / nhãn / màng (độ phình mực lớn)" },
  },
  corrugated: {
    ja: { name: "段ボール直刷り", desc: "段ボールフレキソ（フルート方向の潰れ・カスレ大）" },
    en: { name: "Corrugated Direct", desc: "Direct corrugated flexo (heavy spread & dropout)" },
    vi: { name: "In trực tiếp Carton", desc: "Flexo thùng carton (dễ bít chữ & mất nét mạnh)" },
  },
};

export function getMessages(lang: Lang): Messages {
  return MESSAGES[lang];
}

export function localizePreset(preset: PrintPreset, lang: Lang): { name: string; description: string } {
  if (preset.builtin && BUILTIN_PRESET_I18N[preset.id]) {
    const tr = BUILTIN_PRESET_I18N[preset.id][lang];
    return { name: tr.name, description: tr.desc };
  }
  return { name: preset.name, description: preset.description };
}

export function localizeFinding(f: Finding, lang: Lang): { title: string; reason: string } {
  if (lang === "ja") {
    return { title: f.title, reason: f.reason };
  }

  const ex = f.extra || {};
  const sub = String(ex.sub_type || "");
  const plate = typeof ex.plate === "string" && ex.plate ? ex.plate : "";
  const platePrefix = plate ? `[${plate}] ` : "";
  const collapsed = typeof ex.collapsed_holes === "number" ? ex.collapsed_holes : 0;
  const maxShrink = typeof ex.max_hole_shrink_pct === "number" ? ex.max_hole_shrink_pct : 0;
  const lostPct = typeof ex.lost_area_pct === "number" ? ex.lost_area_pct : 0;
  const bridged = typeof ex.bridged_merges === "number" ? ex.bridged_merges : 0;
  const isNeg = Boolean(ex.negative);

  if (sub === "reg_white_gap") {
    const platesArr = Array.isArray(ex.plates) ? ex.plates.map(String) : [];
    const pairLabel = platesArr.length >= 2 ? `[${platesArr[0]} ↔ ${platesArr[1]}] ` : "";
    const gw = typeof ex.gap_width_mm === "number" ? ex.gap_width_mm.toFixed(2) : (f.measured ?? 0).toFixed(2);
    const gl = typeof ex.gap_length_mm === "number" ? ex.gap_length_mm.toFixed(1) : "0.0";
    if (lang === "en") {
      return {
        title: f.severity === "NG" ? "White Gap (Misregistration / Insufficient Trap)" : "Minor White Gap Warning",
        reason: `${pairLabel}Plate misregistration exposes up to ${gw} mm white gap (length ~${gl} mm).`,
      };
    }
    return {
      title: f.severity === "NG" ? "Hở viền trắng (Lệch bản / Thiếu Trapping)" : "Cảnh báo hở viền trắng nhẹ",
      reason: `${pairLabel}Lệch bản làm lộ khe trắng rộng tối đa ${gw} mm (dài khoảng ${gl} mm).`,
    };
  }

  if (sub === "severe_crush") {
    if (lang === "en") {
      return {
        title: "Unprintable Risk (Severe Ink Clogging)",
        reason: `${platePrefix}${collapsed} enclosed counter hole(s) completely clogged (max -${maxShrink.toFixed(0)}%), making text illegible.`,
      };
    }
    return {
      title: "Nguy cơ không in được (Bít mực nghiêm trọng)",
      reason: `${platePrefix}${collapsed} lỗ trống bên trong chữ bị bít hoàn toàn (tối đa -${maxShrink.toFixed(0)}%), chữ không thể đọc.`,
    };
  }

  if (sub === "severe_loss") {
    if (lang === "en") {
      return {
        title: isNeg ? "Unprintable Risk (Knockout Completely Filled)" : "Unprintable Risk (Severe Stroke Dropout)",
        reason: isNeg
          ? `${platePrefix}Knockout text nearly filled in (lost -${lostPct.toFixed(0)}%).`
          : `${platePrefix}Most strokes dropped out or broken (area -${lostPct.toFixed(0)}%).`,
      };
    }
    return {
      title: isNeg ? "Nguy cơ không in được (Chữ âm bản bị bít)" : "Nguy cơ không in được (Mất nét nghiêm trọng)",
      reason: isNeg
        ? `${platePrefix}Chữ âm bản gần như bị mực lấp hoàn toàn (-${lostPct.toFixed(0)}%).`
        : `${platePrefix}Phần lớn nét chữ bị mất hoặc đứt đoạn (-${lostPct.toFixed(0)}%).`,
    };
  }

  if (sub === "ocr_degraded" || (f.severity === "NG" && (ex.ocr_before || ex.ocr_after))) {
    const before = String(ex.ocr_before ?? "");
    const after = String(ex.ocr_after ?? "");
    const cb = typeof ex.conf_before === "number" ? Math.round(ex.conf_before * 100) : null;
    const ca = typeof ex.conf_after === "number" ? Math.round(ex.conf_after * 100) : null;

    if (lang === "en") {
      const title = "Unprintable Risk (OCR Misread / Unreadable)";
      let reason = "";
      if (!after) {
        reason = `${platePrefix}Unreadable after print (Original: "${before}" ${cb ?? ""}% → Unreadable)`;
      } else if (before !== after) {
        reason = `${platePrefix}OCR misread after print (Original: "${before}" → Simulated: "${after}")`;
      } else {
        reason = `${platePrefix}Legibility dropped sharply ("${before}" confidence ${cb ?? ""}% → ${ca ?? ""}%)`;
      }
      return { title, reason };
    }

    const title = "Nguy cơ không in được (OCR đọc sai / mất chữ)";
    let reason = "";
    if (!after) {
      reason = `${platePrefix}Không thể đọc sau khi in (Gốc: "${before}" ${cb ?? ""}% → Không đọc được)`;
    } else if (before !== after) {
      reason = `${platePrefix}OCR đọc sai sau khi in (Gốc: "${before}" → Mô phỏng: "${after}")`;
    } else {
      reason = `${platePrefix}Độ rõ nét giảm mạnh ("${before}" độ tin cậy ${cb ?? ""}% → ${ca ?? ""}%)`;
    }
    return { title, reason };
  }

  // WARN: Quality Warning
  if (lang === "en") {
    if (sub === "bridging") {
      return {
        title: "Quality Warn (Stroke Bridging / Merging)",
        reason: `${platePrefix}Adjacent strokes merged due to ink gain (${bridged} merged junction(s)).`,
      };
    }
    if (sub === "breakup_and_hole") {
      return {
        title: "Quality Warn (Stroke Breakup & Counter Clogging)",
        reason: `${platePrefix}Stroke dropout/breakup (area -${lostPct.toFixed(0)}%) and enclosed counter shrinkage (-${maxShrink.toFixed(0)}%).`,
      };
    }
    if (sub === "breakup") {
      return {
        title: isNeg ? "Quality Warn (Knockout Fill-in / Breakup)" : "Quality Warn (Stroke Breakup / Dropout)",
        reason: isNeg
          ? `${platePrefix}Knockout stroke narrowed or filled in (remaining ${(100 - lostPct).toFixed(0)}%).`
          : `${platePrefix}Stroke disconnected or partially dropped out (area -${lostPct.toFixed(0)}%).`,
      };
    }
    return {
      title: "Quality Warn (Counter Hole Clogging / Shrinkage)",
      reason:
        collapsed > 0
          ? `${platePrefix}${collapsed} enclosed counter hole(s) completely clogged (max -${maxShrink.toFixed(0)}%).`
          : `${platePrefix}Enclosed counter hole severely shrunk (max -${maxShrink.toFixed(0)}%).`,
    };
  }

  // Vietnamese
  if (sub === "bridging") {
    return {
      title: "Cảnh báo chất lượng (Dính nét / Bết mực)",
      reason: `${platePrefix}Các nét chữ liền kề bị dính vào nhau do mực nở (${bridged} vị trí).`,
    };
  }
  if (sub === "breakup_and_hole") {
    return {
      title: "Cảnh báo chất lượng (Đứt nét & Bít lỗ chữ)",
      reason: `${platePrefix}Nét chữ bị đứt/mất (-${lostPct.toFixed(0)}%) và lỗ trống bên trong bị thu hẹp (-${maxShrink.toFixed(0)}%).`,
    };
  }
  if (sub === "breakup") {
    return {
      title: isNeg ? "Cảnh báo chất lượng (Bít nét chữ âm bản)" : "Cảnh báo chất lượng (Đứt nét / Mất nét)",
      reason: isNeg
        ? `${platePrefix}Chữ âm bản bị mực lấp hoặc đứt đoạn (còn lại ${(100 - lostPct).toFixed(0)}%).`
        : `${platePrefix}Nét chữ bị đứt đoạn hoặc mất một phần (-${lostPct.toFixed(0)}%).`,
    };
  }
  return {
    title: "Cảnh báo chất lượng (Bít / Thu hẹp lỗ trống chữ)",
    reason:
      collapsed > 0
        ? `${platePrefix}${collapsed} lỗ trống bên trong chữ bị bít hoàn toàn (tối đa -${maxShrink.toFixed(0)}%).`
        : `${platePrefix}Lỗ trống bên trong chữ bị thu hẹp nghiêm trọng (tối đa -${maxShrink.toFixed(0)}%).`,
  };
}
