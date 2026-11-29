/* Chamber Heat — Client-side parliamentary fallacy & emotional heat analyzer
 * Runs real trained weights from src/task2_fall (demo/data/web_model.json)
 * plus curated database examples with full task2_model.joblib predictions
 * and domain-grounded explanations (demo/data/examples.json).
 */

const CATEGORY_META = {
  fallacy_ad_hominem: {
    label: "Ad hominem",
    color: "#E41A1C",
    markClass: "",
    core: true,
    heatBeta: "+1.38 SD",
    interrBeta: "+1.12 pp",
    mechanism:
      "personal attacks, impugning opponents' motives, or questioning their good faith rather than addressing policy substance",
    audienceEffect:
      "The strongest driver of emotional heat in our corpus (+1.38 SD after controls) and a direct trigger of interruptions (+1.12 pp): personal attacks put opponents on the defensive while rallying one's own benches.",
    tip:
      "Refocus the critique on measurable effects of the bill rather than questioning colleagues' motives or integrity.",
  },
  fallacy_appel_emotion: {
    label: "Appeal to emotion",
    color: "#FF7F00",
    markClass: "cat-emotion",
    core: true,
    heatBeta: "+1.02 SD",
    interrBeta: "+0.07 pp",
    mechanism:
      "affective dramatisation (fear, outrage, tragedy) substituting for substantive evidence",
    audienceEffect:
      "Positive control in our study (+1.02 SD emotional heat): consistent with Osnabrügge et al. (2021), emotive rhetoric is deployed strategically to mobilize the floor and external audiences.",
    tip:
      "Keep the legitimate human stakes while grounding them in verifiable figures or a concrete legislative amendment.",
  },
  fallacy_slogan: {
    label: "Slogan",
    color: "#BE185D",
    markClass: "cat-slogan",
    core: true,
    heatBeta: "+0.80 SD",
    interrBeta: "+2.29 pp",
    mechanism:
      "catchy stock phrases, binary contrasts, or punchlines that bypass nuanced trade-offs",
    audienceEffect:
      "Shows the largest point lift in explicit chamber reactions (+2.29 pp) and nearly tripled in frequency since 2000: Heritage & Greatbatch (1986) show such formats systematically cue applause.",
    tip:
      "Pair the memorable contrast with the empirical or budgetary mechanism supporting the claim.",
  },
  fallacy_fausse_cause: {
    label: "False cause",
    color: "#66A61E",
    markClass: "",
    core: true,
    heatBeta: "+0.64 SD",
    interrBeta: "−1.16 pp",
    mechanism:
      "causal shortcut attributing a complex outcome to a single factor without supporting proof",
    audienceEffect:
      "Raises emotional heat (+0.64 SD) through polemical simplification, yet stays on policy terrain and triggers fewer chamber disruptions than ad hominem.",
    tip:
      "Spell out the causal chain and acknowledge confounding factors before arguing for your priority lever.",
  },
  fallacy_pente_glissante: {
    label: "Slippery slope",
    color: "#A65628",
    markClass: "",
    core: true,
    heatBeta: "+0.52 SD",
    interrBeta: "−0.14 pp",
    mechanism:
      "catastrophising chain claiming a modest step will inevitably trigger extreme consequences",
    audienceEffect:
      "Carries the most moderate controlled heat effect (+0.52 SD) among Goffredo's six categories and no significant rise in interruptions (−0.14 pp).",
    tip:
      "Identify the specific legal safeguard missing from the clause instead of invoking an extreme hypothetical scenario.",
  },
  fallacy_appel_autorite: {
    label: "Appeal to authority",
    color: "#0F766E",
    markClass: "cat-control",
    core: true,
    heatBeta: "+0.77 SD",
    interrBeta: "−0.99 pp",
    mechanism:
      "invoking institutional authority, rules, or status to close debate rather than arguing the merits",
    audienceEffect:
      "Negative control in our study: unlike ad hominem or slogans, appeal to authority is associated with a significant drop in interruptions (−0.99 pp, p = 0.003), tending to cool the floor down.",
    tip:
      "Cite the specific findings or legal criteria of the authority invoked so the chamber can debate the substance.",
  },
  fallacy_homme_de_paille: {
    label: "Straw man",
    color: "#984EA3",
    markClass: "",
    core: false,
    mechanism: "distorting or caricaturing an opponent's position to make it easier to attack",
  },
  fallacy_generalisation_hative: {
    label: "Hasty generalisation",
    color: "#377EB8",
    markClass: "",
    core: false,
    mechanism: "extrapolating from an isolated case or anecdote to an entire policy or group",
  },
  fallacy_tu_quoque: {
    label: "Tu quoque / Hypocrisy",
    color: "#4DAF4A",
    markClass: "",
    core: false,
    mechanism: "dismissing an argument by accusing the speaker of past inconsistency or hypocrisy",
  },
  fallacy_faux_dilemme: {
    label: "False dilemma",
    color: "#1B9E77",
    markClass: "",
    core: false,
    mechanism: "artificially reducing debate to two extreme options while hiding viable alternatives",
  },
  fallacy_appel_popularite: {
    label: "Appeal to popularity",
    color: "#E6AB02",
    markClass: "",
    core: false,
    mechanism: "invoking assumed public consensus (\"everyone knows...\") in place of evidence",
  },
  fallacy_autre: {
    label: "Other fallacy",
    color: "#555555",
    markClass: "",
    core: false,
    mechanism: "questionable rhetorical move (biting sarcasm, diversion, or moving the goalposts)",
  },
};

const PARL_NAMES = {
  assemblee: "French National Assembly",
  senat: "French Senate",
  uk_commons: "UK House of Commons",
  us_congress: "US Congress",
};

const PRESETS = {
  hot: {
    source: "uk_commons",
    text:
      "Mr. Speaker, enough is enough! Your only goal with this disastrous bill is to crush working families and destroy our public services. " +
      "Why would anyone believe a single word from Ministers who have broken every promise they made over the last three years? " +
      "If this House votes for this measure today, tomorrow our hospitals and schools will be dismantled!",
  },
  calm: {
    source: "senat",
    text:
      "Mr. Speaker, this amendment proposes an annual independent assessment of the fiscal impact of the programme in rural municipalities. " +
      "Committee hearings showed that take-up rates vary substantially depending on local administrative capacity. " +
      "Publishing standardized evaluation metrics ahead of next year's budget will allow the House to adjust eligibility criteria on shared evidence.",
  },
};

// Mirror Python regexes from src/task2_fall/export_web_assets.py
const STAGE_RE = /[\(\[][^\(\)\[\]]{1,120}[\)\]]/g;
const WORD_RE = /[A-Za-zÀ-ÖØ-öø-ÿ]+/g;
const TOKEN_ASCII_RE = /\b[a-z]{2,}\b/g;
const SECOND_PERS_RE = /\b(you|your|yours|yourself|vous|votre|vos|tu|ton|ta|tes|toi)\b/gi;
const NEG_RE = /\b(not|never|no|none|nothing|neither|cannot|pas|jamais|aucun|aucune|rien|ni|non|ne)\b/gi;
const CONFRONT_RE = /\b(shame|disgrace|fail|failed|failure|lie|lies|hypocrisy|hypocrite|corrupt|disaster|catastrophe|scandal|scandale|honte|mensonge|echec|faillite|inacceptable|irresponsable|mepris|tromper|detruire|destroy|ruin|attack|blame|guilty|coupable|catastrophique)\b/gi;
const EMOT_RE = /\b(suffering|suffer|souffrance|souffrent|fear|peur|danger|crisis|crise|tragedy|tragedie|victims|victimes|families|familles|children|enfants|lives|vies|death|mort|urgent|urgence|dramatique|misere|pauvrete|poverty|despair|colere|anger|outrage|indignation)\b/gi;
const SLOGAN_RE = /\b(enough is enough|ca suffit|il faut|we must|wake up|reveillez|stop|arretez|never again|plus jamais|time to act|unacceptable)\b/gi;

let webModel = null;
let vocabMap = null;
let examplesData = [];
let vaTimeline = null;
let activeExample = null;
let activeFilter = "all";
let lastResult = null;

// Temporal VA explorer state
const VA_PALETTE_LIST = [
  "#CFCFCF", // 0 Non-fallacious
  "#00BFC4", // 1 Appeal to authority
  "#66A61E", // 2 False cause
  "#E6AB02", // 3 Appeal to popularity
  "#1B9E77", // 4 False dilemma
  "#F781BF", // 5 Slogan
  "#A65628", // 6 Slippery slope
  "#4DAF4A", // 7 Tu quoque / Whataboutism
  "#377EB8", // 8 Hasty generalisation
  "#984EA3", // 9 Straw man
  "#444444", // 10 Other fallacy
  "#FF7F00", // 11 Appeal to emotion
  "#E41A1C", // 12 Ad hominem
];
let vaSelectedCat = null; // null = all categories
let vaPlayTimer = null;
let vaVisibleForeground = []; // [{x, y, pt}] for hover tooltip

// DOM refs
const el = {
  examplesList: document.getElementById("examplesList"),
  speechForm: document.getElementById("speechForm"),
  parliamentSelect: document.getElementById("parliamentSelect"),
  speechInput: document.getElementById("speechInput"),
  wordCounter: document.getElementById("wordCounter"),
  modeBadge: document.getElementById("modeBadge"),
  latencyTag: document.getElementById("latencyTag"),
  fallacyStatusPill: document.getElementById("fallacyStatusPill"),
  fallacyProbVal: document.getElementById("fallacyProbVal"),
  fallacySub: document.getElementById("fallacySub"),
  fallacyBar: document.getElementById("fallacyBar"),
  heatLevelPill: document.getElementById("heatLevelPill"),
  heatVal: document.getElementById("heatVal"),
  heatSdVal: document.getElementById("heatSdVal"),
  heatBar: document.getElementById("heatBar"),
  reactionLevelPill: document.getElementById("reactionLevelPill"),
  reactionVal: document.getElementById("reactionVal"),
  reactionSub: document.getElementById("reactionSub"),
  reactionBar: document.getElementById("reactionBar"),
  highlightedText: document.getElementById("highlightedText"),
  highlightMeta: document.getElementById("highlightMeta"),
  triggerTokensRow: document.getElementById("triggerTokensRow"),
  interpSourceBadge: document.getElementById("interpSourceBadge"),
  interpWhyFlagged: document.getElementById("interpWhyFlagged"),
  interpWhyBoils: document.getElementById("interpWhyBoils"),
  interpTip: document.getElementById("interpTip"),
  interpRefs: document.getElementById("interpRefs"),
  categoryBars: document.getElementById("categoryBars"),
  toggleExtended: document.getElementById("toggleExtended"),
  wbHeatChart: document.getElementById("wbHeatChart"),
  wbInterrChart: document.getElementById("wbInterrChart"),
  vaCanvas: document.getElementById("vaCanvas"),
  vaTooltip: document.getElementById("vaTooltip"),
  vaYearSlider: document.getElementById("vaYearSlider"),
  vaYearBadge: document.getElementById("vaYearBadge"),
  vaPlayBtn: document.getElementById("vaPlayBtn"),
  vaWindowSelect: document.getElementById("vaWindowSelect"),
  vaParlSelect: document.getElementById("vaParlSelect"),
  vaLegendList: document.getElementById("vaLegendList"),
  vaResetCatBtn: document.getElementById("vaResetCatBtn"),
  vaCountVal: document.getElementById("vaCountVal"),
  vaRateVal: document.getElementById("vaRateVal"),
  vaHeatVal: document.getElementById("vaHeatVal"),
};

function stripAccents(str) {
  return str.normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function sigmoid(z) {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

function countMatches(re, text) {
  const m = text.match(re);
  return m ? m.length : 0;
}

// Extract exact TF-IDF (sublinear TF + L2 norm) & 12 light features matching Python export
function featurizeSpeech(rawText, parliament) {
  const cleaned = rawText.replace(STAGE_RE, " ");
  const asciiLow = stripAccents(cleaned).toLowerCase();

  // 1. Word 1-2 n-gram TF-IDF
  const tokens = asciiLow.match(TOKEN_ASCII_RE) || [];
  const tfCounts = new Map();
  for (let i = 0; i < tokens.length; i++) {
    const uni = tokens[i];
    const idx1 = vocabMap.get(uni);
    if (idx1 !== undefined) tfCounts.set(idx1, (tfCounts.get(idx1) || 0) + 1);
    if (i + 1 < tokens.length) {
      const bi = uni + " " + tokens[i + 1];
      const idx2 = vocabMap.get(bi);
      if (idx2 !== undefined) tfCounts.set(idx2, (tfCounts.get(idx2) || 0) + 1);
    }
  }

  const idf = webModel.tfidf.idf;
  const tfidfVec = new Map();
  let normSq = 0;
  for (const [idx, count] of tfCounts.entries()) {
    const val = (1 + Math.log(count)) * idf[idx];
    tfidfVec.set(idx, val);
    normSq += val * val;
  }
  const norm = Math.sqrt(normSq);
  if (norm > 1e-12) {
    for (const [idx, val] of tfidfVec.entries()) {
      tfidfVec.set(idx, val / norm);
    }
  }

  // 2. 12 light linguistic features
  const words = cleaned.match(WORD_RE) || [];
  const nW = Math.max(words.length, 1);
  const nC = Math.max(cleaned.length, 1);
  const excl = (cleaned.match(/!/g) || []).length;
  const quest = (cleaned.match(/\?/g) || []).length;
  let upper = 0;
  for (const w of words) {
    if (w.length > 1 && w === w.toUpperCase() && w !== w.toLowerCase()) upper++;
  }

  const rawLight = [
    Math.log1p(nW),
    Math.log1p(nC),
    excl > 0 ? 1.0 : 0.0,
    (100.0 * excl) / nW,
    quest > 0 ? 1.0 : 0.0,
    (100.0 * quest) / nW,
    upper / nW,
    countMatches(SECOND_PERS_RE, asciiLow) / nW,
    countMatches(NEG_RE, asciiLow) / nW,
    countMatches(CONFRONT_RE, asciiLow) / nW,
    countMatches(EMOT_RE, asciiLow) / nW,
    countMatches(SLOGAN_RE, asciiLow) / nW,
  ];

  const means = webModel.light_scaler.mean;
  const scales = webModel.light_scaler.scale;
  const scaledLight = rawLight.map((v, i) => (v - means[i]) / (scales[i] || 1));

  const parlIdx = webModel.meta.parliaments.indexOf(parliament);

  return {
    tfidfVec,
    parlIdx,
    scaledLight,
    rawStats: {
      nWords: words.length,
      excl,
      quest,
      secondPersCount: countMatches(SECOND_PERS_RE, asciiLow),
      secondPersDensity: rawLight[7],
      confrontCount: countMatches(CONFRONT_RE, asciiLow),
      emotCount: countMatches(EMOT_RE, asciiLow),
      sloganCount: countMatches(SLOGAN_RE, asciiLow),
    },
  };
}

function dotLinearModel(modelSpec, feat) {
  let score = modelSpec.intercept;
  const tw = modelSpec.tfidf_weights;
  for (const [idx, val] of feat.tfidfVec.entries()) {
    const w = tw[String(idx)];
    if (w !== undefined) score += w * val;
  }
  if (feat.parlIdx >= 0 && feat.parlIdx < modelSpec.parl_weights.length) {
    score += modelSpec.parl_weights[feat.parlIdx];
  }
  for (let i = 0; i < feat.scaledLight.length; i++) {
    score += modelSpec.light_weights[i] * feat.scaledLight[i];
  }
  return score;
}

function topContributingTerms(modelSpec, feat, limit = 6) {
  const tw = modelSpec.tfidf_weights;
  const vocab = webModel.tfidf.vocab;
  const contribs = [];
  for (const [idx, val] of feat.tfidfVec.entries()) {
    const w = tw[String(idx)];
    if (w !== undefined && w * val > 0.03) {
      contribs.push({ term: vocab[idx], score: w * val });
    }
  }
  contribs.sort((a, b) => b.score - a.score);
  return contribs.slice(0, limit);
}

// Split speech into sentences while keeping original substrings
function splitSentences(text) {
  const parts = text.match(/[^.!?\n]+[.!?…]*(?:\s+|$)|\n+/g);
  if (!parts) return [text];
  return parts.filter((s) => s.trim().length > 0);
}

function runBrowserInference(text, parliament) {
  const t0 = performance.now();
  const feat = featurizeSpeech(text, parliament);

  const fallSpec = webModel.binary_models.fallacieux;
  const fallProba = sigmoid(dotLinearModel(fallSpec, feat));
  const fallFlag = fallProba >= fallSpec.threshold;

  const categoryProbas = {};
  const categoryFlags = {};
  for (const key of webModel.meta.all_fallacy_types) {
    const spec = webModel.binary_models[key];
    const p = sigmoid(dotLinearModel(spec, feat));
    categoryProbas[key] = p;
    categoryFlags[key] = p >= spec.threshold;
  }

  const predHeat = dotLinearModel(webModel.regression_models.heat, feat);
  const predHeatSd = (predHeat - webModel.meta.heat_mean) / webModel.meta.heat_std;
  const predReaction = dotLinearModel(webModel.regression_models.audience_reaction_score, feat);

  // Sentence-level passage localization
  const sentences = splitSentences(text);
  let bestSentence = null;
  let bestDominantCat = "fallacy_ad_hominem";

  if (sentences.length > 0) {
    const scored = sentences.map((s) => {
      const sf = featurizeSpeech(s, parliament);
      const pFall = sigmoid(dotLinearModel(fallSpec, sf));
      let topCat = "fallacy_ad_hominem";
      let topCatP = -1;
      for (const key of webModel.meta.core_fallacy_types) {
        const cp = sigmoid(dotLinearModel(webModel.binary_models[key], sf));
        if (cp > topCatP) {
          topCatP = cp;
          topCat = key;
        }
      }
      return { text: s.trim(), pFall, topCat, topCatP };
    });
    scored.sort((a, b) => b.pFall - a.pFall);
    bestSentence = scored[0].text;
    bestDominantCat = scored[0].topCat;
  }

  const flaggedCats = webModel.meta.all_fallacy_types
    .filter((k) => categoryFlags[k])
    .sort((a, b) => categoryProbas[b] - categoryProbas[a]);

  const rankedCore = [...webModel.meta.core_fallacy_types].sort(
    (a, b) => categoryProbas[b] - categoryProbas[a]
  );
  const dominantCat = flaggedCats[0] || rankedCore[0];

  const triggerTerms = topContributingTerms(fallSpec, feat, 6);
  const interpretation = buildDynamicInterpretation({
    fallFlag,
    fallProba,
    flaggedCats,
    dominantCat,
    predHeat,
    predHeatSd,
    predReaction,
    rawStats: feat.rawStats,
    bestSentence,
  });

  const elapsedMs = performance.now() - t0;

  return {
    mode: "live",
    source: parliament,
    text,
    fallacieuxProba: fallProba,
    fallacieuxFlag: fallFlag,
    fallacieuxThreshold: fallSpec.threshold,
    categoryProbas,
    categoryFlags,
    heat: predHeat,
    heatSd: predHeatSd,
    reactionScore: predReaction,
    observedReactionCue: null,
    highlightedPassage: fallFlag || fallProba >= 0.42 ? bestSentence : null,
    highlightCategory: dominantCat || bestDominantCat,
    triggerTerms,
    interpretation,
    latencyMs: elapsedMs,
  };
}

function buildDynamicInterpretation({
  fallFlag,
  fallProba,
  flaggedCats,
  dominantCat,
  predHeat,
  predHeatSd,
  predReaction,
  rawStats,
  bestSentence,
}) {
  const domMeta = CATEGORY_META[dominantCat] || CATEGORY_META.fallacy_ad_hominem;
  const signals = [];
  if (rawStats.secondPersCount >= 2) {
    signals.push(`direct second-person address (${rawStats.secondPersCount} "you/vous" cues)`);
  }
  if (rawStats.excl > 0) {
    signals.push(`exclamatory punctuation (${rawStats.excl} "!")`);
  }
  if (rawStats.confrontCount > 0) {
    signals.push(`confrontational vocabulary (${rawStats.confrontCount} cues)`);
  }
  if (rawStats.emotCount > 0) {
    signals.push(`dramatic emotional cues (${rawStats.emotCount} matches)`);
  }
  if (rawStats.sloganCount > 0) {
    signals.push("mobilizing / slogan framing");
  }
  const signalText =
    signals.length > 0
      ? `Observable linguistic cues: ${signals.join(", ")}.`
      : "No single aggressive lexical cue dominates; the score reflects combined n-gram and structural patterns.";

  if (!fallFlag && fallProba < 0.42) {
    const heatComment =
      predHeatSd >= 1.0
        ? `Estimated emotional heat remains elevated (${predHeat >= 0 ? "+" : ""}${predHeat.toFixed(2)}, ${predHeatSd >= 0 ? "+" : ""}${predHeatSd.toFixed(2)} SD), pointing to a serious or passionate topic rather than fallacious reasoning.`
        : `Estimated emotional heat is moderate (${predHeat >= 0 ? "+" : ""}${predHeat.toFixed(2)}, ${predHeatSd >= 0 ? "+" : ""}${predHeatSd.toFixed(2)} SD), in the typical range for substantive floor debate.`;
    return {
      sourceLabel: "Dynamic interpretation (in-browser CPU model)",
      whyFlagged: `No potentially fallacious reasoning crossed the alert threshold (probability = ${(fallProba * 100).toFixed(0)}%). ${signalText}`,
      whyBoils: `${heatComment} Predicted disruption / audience-reaction risk stays contained (audience reaction score = ${predReaction >= 0 ? "+" : ""}${predReaction.toFixed(2)} SD within chamber).`,
      tip:
        "The speech stays focused on substance without personal attacks or caricature — a strong basis for constructive parliamentary deliberation.",
      refs: "Text-native src/task2_fall model (ROC-AUC 0.873) · White Book Group 33",
    };
  }

  const activeNames = (flaggedCats.length ? flaggedCats : [dominantCat])
    .slice(0, 3)
    .map((k) => CATEGORY_META[k]?.label || k)
    .join(", ");
  const snippet = bestSentence ? `"${bestSentence.slice(0, 150)}${bestSentence.length > 150 ? "…" : ""}"` : "the highlighted passage";

  return {
    sourceLabel: "Dynamic interpretation (in-browser CPU model)",
    whyFlagged:
      `Primary category(ies) flagged: ${activeNames}. The model singles out ${snippet} ` +
      `because it exhibits hallmark patterns of ${domMeta.label.toLowerCase()} (${domMeta.mechanism}). ${signalText}`,
    whyBoils:
      `${domMeta.audienceEffect || "This rhetorical move tends to polarize the floor and heighten chamber tension."} ` +
      `On this draft, predicted emotional heat reaches ${predHeat >= 0 ? "+" : ""}${predHeat.toFixed(2)} (${predHeatSd >= 0 ? "+" : ""}${predHeatSd.toFixed(2)} SD) ` +
      `and the audience-reaction score is ${predReaction >= 0 ? "+" : ""}${predReaction.toFixed(2)} SD relative to the chamber baseline.`,
    tip:
      domMeta.tip ||
      "Ground the critique in verifiable impacts of the bill to keep debate centered on substance.",
    refs: "Goffredo et al. (2022) · Algan et al. (2025) · Jordan et al. (2017) · Osnabrügge et al. (2021)",
  };
}

function buildCuratedResult(example) {
  const pred = example.full_model_pred;
  const obs = example.observed;
  const activeCats = obs.active_categories;
  const dominantCat = activeCats[0] || "fallacy_ad_hominem";

  return {
    mode: "curated",
    example,
    source: example.source,
    text: example.clean_text,
    fallacieuxProba: pred.fallacieux_proba,
    fallacieuxFlag: obs.fallacieux,
    fallacieuxThreshold: webModel.binary_models.fallacieux.threshold,
    categoryProbas: pred.category_probas,
    categoryFlags: Object.fromEntries(
      webModel.meta.all_fallacy_types.map((k) => [k, activeCats.includes(k) || pred.category_flags[k]])
    ),
    observedCategories: new Set(activeCats),
    heat: pred.heat,
    heatSd: pred.heat_sd,
    observedHeat: obs.heat,
    observedHeatSd: obs.heat_sd,
    reactionScore: pred.audience_reaction_score,
    observedReactionCue: obs.audience_reaction_cue_any,
    highlightedPassage: example.suspected_passage,
    highlightCategory: dominantCat,
    triggerTerms: [],
    interpretation: {
      sourceLabel: `Curated interpretation · Speech #${example.id} (${example.date})`,
      whyFlagged: example.interpretation.why_flagged,
      whyBoils: example.interpretation.why_chamber_boils,
      tip: example.interpretation.pre_delivery_tip,
      refs: example.interpretation.literature_ref,
    },
    latencyMs: null,
  };
}

function renderHighlightedSpeech(text, passage, categoryKey) {
  const meta = CATEGORY_META[categoryKey] || CATEGORY_META.fallacy_ad_hominem;
  const markClass = meta.markClass || "";

  let html = "";
  if (passage && passage.trim().length >= 8) {
    const idx = text.indexOf(passage);
    if (idx !== -1) {
      const before = text.slice(0, idx);
      const match = text.slice(idx, idx + passage.length);
      const after = text.slice(idx + passage.length);
      html =
        formatStageCues(escapeHtml(before)) +
        `<mark class="fallacy-mark ${markClass}">${escapeHtml(match)}<span class="mark-tag ${markClass}">${escapeHtml(meta.label)}</span></mark>` +
        formatStageCues(escapeHtml(after));
    } else {
      const needle = passage.slice(0, Math.min(70, passage.length)).toLowerCase();
      const idxLow = text.toLowerCase().indexOf(needle);
      if (idxLow !== -1) {
        const end = Math.min(text.length, idxLow + passage.length);
        html =
          formatStageCues(escapeHtml(text.slice(0, idxLow))) +
          `<mark class="fallacy-mark ${markClass}">${escapeHtml(text.slice(idxLow, end))}<span class="mark-tag ${markClass}">${escapeHtml(meta.label)}</span></mark>` +
          formatStageCues(escapeHtml(text.slice(end)));
      }
    }
  }

  if (!html) {
    html = formatStageCues(escapeHtml(text));
  }
  return html;
}

function formatStageCues(escapedHtml) {
  return escapedHtml.replace(
    /(\([^()]{3,120}(?:Applaudissements|Protestations|Exclamations|Rires|Très bien|Bravo|Interruptions|Laughter|Applause)[^()]*\))/gi,
    '<span class="stage-cue">$1</span>'
  );
}

function renderResult(res) {
  lastResult = res;

  // Mode badge
  if (res.mode === "curated") {
    el.modeBadge.className = "mode-badge mode-curated";
    el.modeBadge.textContent = `Dataset sample_x_test_enriched · Full model (207 features + TF-IDF) · ${PARL_NAMES[res.source]}`;
    el.latencyTag.textContent = `id=${res.example.id} · ${res.example.date}`;
  } else {
    el.modeBadge.className = "mode-badge mode-live";
    el.modeBadge.textContent = `Custom input · In-browser CPU model (src/task2_fall) · ${PARL_NAMES[res.source]}`;
    el.latencyTag.textContent = `Inference: ${res.latencyMs.toFixed(1)} ms`;
  }

  // KPI 1: Fallacy
  const pct = Math.round(res.fallacieuxProba * 100);
  el.fallacyProbVal.textContent = `${pct}%`;
  el.fallacyBar.style.width = `${Math.max(4, pct)}%`;
  if (res.fallacieuxFlag) {
    el.fallacyStatusPill.className = "status-pill pill-danger";
    el.fallacyStatusPill.textContent = "Flagged";
    el.fallacyBar.style.backgroundColor = "#c83e3b";
  } else if (res.fallacieuxProba >= 0.35) {
    el.fallacyStatusPill.className = "status-pill pill-warn";
    el.fallacyStatusPill.textContent = "Borderline";
    el.fallacyBar.style.backgroundColor = "#d97706";
  } else {
    el.fallacyStatusPill.className = "status-pill pill-safe";
    el.fallacyStatusPill.textContent = "Not flagged";
    el.fallacyBar.style.backgroundColor = "#15803d";
  }
  el.fallacySub.textContent =
    res.mode === "curated"
      ? `full model (annotated: ${res.example.observed.fallacieux ? "yes" : "no"})`
      : `F1 threshold: ${Math.round(res.fallacieuxThreshold * 100)}%`;

  // KPI 2: Emotional Heat
  const displayHeat = res.mode === "curated" ? res.observedHeat : res.heat;
  const displayHeatSd = res.mode === "curated" ? res.observedHeatSd : res.heatSd;
  el.heatVal.textContent = `${displayHeat >= 0 ? "+" : ""}${displayHeat.toFixed(2)}`;
  el.heatSdVal.textContent =
    res.mode === "curated"
      ? `${displayHeatSd >= 0 ? "+" : ""}${displayHeatSd.toFixed(2)} SD · predicted ${res.heat >= 0 ? "+" : ""}${res.heat.toFixed(2)}`
      : `${displayHeatSd >= 0 ? "+" : ""}${displayHeatSd.toFixed(2)} SD (est_A − est_V)`;

  const heatPct = Math.max(4, Math.min(100, ((displayHeat + 0.65) / 1.55) * 100));
  el.heatBar.style.width = `${heatPct}%`;
  el.heatBar.style.backgroundColor = "rgba(19, 34, 56, 0.78)";
  if (displayHeatSd >= 1.6) {
    el.heatLevelPill.className = "status-pill pill-danger";
    el.heatLevelPill.textContent = "Very hot";
  } else if (displayHeatSd >= 0.6) {
    el.heatLevelPill.className = "status-pill pill-warn";
    el.heatLevelPill.textContent = "Elevated";
  } else {
    el.heatLevelPill.className = "status-pill pill-calm";
    el.heatLevelPill.textContent = "Calm / moderate";
  }

  // KPI 3: Audience Reaction Score
  el.reactionVal.textContent = `${res.reactionScore >= 0 ? "+" : ""}${res.reactionScore.toFixed(2)} SD`;
  const reactPct = Math.max(6, Math.min(100, ((res.reactionScore + 0.6) / 2.2) * 100));
  el.reactionBar.style.width = `${reactPct}%`;
  if (res.observedReactionCue === 1) {
    el.reactionLevelPill.className = "status-pill pill-danger";
    el.reactionLevelPill.textContent = "Observed cue";
    el.reactionBar.style.backgroundColor = "#c83e3b";
    el.reactionSub.textContent = "explicit cue in minutes";
  } else if (res.reactionScore >= 0.35) {
    el.reactionLevelPill.className = "status-pill pill-warn";
    el.reactionLevelPill.textContent = "Elevated risk";
    el.reactionBar.style.backgroundColor = "#d97706";
    el.reactionSub.textContent = "above chamber baseline";
  } else {
    el.reactionLevelPill.className = "status-pill pill-neutral";
    el.reactionLevelPill.textContent = "Baseline";
    el.reactionBar.style.backgroundColor = "#1c3d6e";
    el.reactionSub.textContent = "standardized within chamber";
  }

  // Highlighted passage
  el.highlightedText.innerHTML = renderHighlightedSpeech(
    res.text,
    res.highlightedPassage,
    res.highlightCategory
  );
  el.highlightMeta.textContent = res.highlightedPassage
    ? res.mode === "curated"
      ? "Annotated passage from dataset"
      : "Highest-contributing sentence"
    : "No passage above alert threshold";

  if (res.triggerTerms && res.triggerTerms.length > 0 && (res.fallacieuxFlag || res.fallacieuxProba >= 0.35)) {
    el.triggerTokensRow.classList.remove("hidden");
    el.triggerTokensRow.innerHTML =
      `<span>Top positive triggers:</span>` +
      res.triggerTerms.map((t) => `<span class="token-pill">${escapeHtml(t.term)}</span>`).join("");
  } else {
    el.triggerTokensRow.classList.add("hidden");
    el.triggerTokensRow.innerHTML = "";
  }

  // Interpretation card
  el.interpSourceBadge.textContent = res.interpretation.sourceLabel;
  el.interpWhyFlagged.textContent = res.interpretation.whyFlagged;
  el.interpWhyBoils.textContent = res.interpretation.whyBoils;
  el.interpTip.textContent = res.interpretation.tip;
  el.interpRefs.textContent = `References: ${res.interpretation.refs}`;

  // Category breakdown bars
  renderCategoryBars(res);
}

function renderCategoryBars(res) {
  const showAll = el.toggleExtended.checked;
  const keys = showAll ? webModel.meta.all_fallacy_types : webModel.meta.core_fallacy_types;

  const sortedKeys = [...keys].sort((a, b) => {
    const oa = res.observedCategories?.has(a) ? 1 : 0;
    const ob = res.observedCategories?.has(b) ? 1 : 0;
    if (oa !== ob) return ob - oa;
    return (res.categoryProbas[b] || 0) - (res.categoryProbas[a] || 0);
  });

  el.categoryBars.innerHTML = sortedKeys
    .map((key) => {
      const meta = CATEGORY_META[key];
      const p = res.categoryProbas[key] || 0;
      const pct = Math.round(p * 100);
      const thr = webModel.binary_models[key].threshold;
      const thrPct = Math.round(thr * 100);
      const isObserved = res.observedCategories?.has(key);
      const isFlagged = Boolean(res.categoryFlags[key]) || isObserved;

      return `
        <div class="cat-row ${isFlagged ? "flagged" : ""}">
          <div class="cat-name">
            <span class="cat-dot" style="background:${meta.color}"></span>
            <span>${escapeHtml(meta.label)}${isObserved ? " ★" : ""}</span>
          </div>
          <div class="cat-track" title="Probability: ${pct}% (threshold: ${thrPct}%)">
            <div class="cat-fill" style="width:${Math.max(2, pct)}%; background:${meta.color}; opacity:${isFlagged ? 0.95 : 0.45}"></div>
            <div class="cat-thr" style="left:${thrPct}%"></div>
          </div>
          <div class="cat-val">${pct}%</div>
        </div>
      `;
    })
    .join("");
}

function renderExamplesList() {
  const filtered = examplesData.filter((ex) => {
    if (activeFilter === "all") return true;
    if (activeFilter === "contrast") return ex.badge_type === "control_neg" || ex.badge_type === "clean_hot";
    return ex.badge_type === activeFilter;
  });

  el.examplesList.innerHTML = filtered
    .map((ex) => {
      const isSel = activeExample && activeExample.id === ex.id;
      let heatClass = "warm";
      if (!ex.observed.fallacieux) heatClass = "clean";
      else if (ex.badge_type === "control_neg") heatClass = "calm";
      else if (ex.observed.heat >= 0.55) heatClass = "hot";

      const heatStr = `${ex.observed.heat >= 0 ? "+" : ""}${ex.observed.heat.toFixed(2)}`;
      return `
        <button type="button" class="example-card ${isSel ? "selected" : ""}" data-id="${ex.id}">
          <div class="ex-top">
            <span class="ex-title">${escapeHtml(ex.short_title)}</span>
            <span class="ex-heat ${heatClass}">heat ${heatStr}</span>
          </div>
          <span class="ex-tag">${escapeHtml(ex.tag)}</span>
        </button>
      `;
    })
    .join("");

  el.examplesList.querySelectorAll(".example-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = Number(btn.dataset.id);
      const ex = examplesData.find((e) => e.id === id);
      if (ex) selectCuratedExample(ex);
    });
  });
}

function selectCuratedExample(ex) {
  activeExample = ex;
  el.parliamentSelect.value = ex.source;
  el.speechInput.value = ex.clean_text;
  updateWordCounter();
  renderExamplesList();
  renderResult(buildCuratedResult(ex));
}

function renderWhiteBookCharts() {
  const effects = webModel.white_book_effects;

  // Panel 1: Heat beta in SD (range -0.1 to +1.65)
  const hMin = -0.1;
  const hMax = 1.65;
  const toHeatPct = (v) => ((v - hMin) / (hMax - hMin)) * 100;
  const hZero = toHeatPct(0);

  el.wbHeatChart.innerHTML = effects
    .map((ef) => {
      const left = toHeatPct(ef.heat_ci_low);
      const right = toHeatPct(ef.heat_ci_high);
      const dot = toHeatPct(ef.heat_beta_sd);
      const roleClass =
        ef.role === "positive_control" ? "pos-ctrl" : ef.role === "negative_control" ? "neg" : "";
      const tag =
        ef.role === "positive_control"
          ? '<span class="ctrl-tag ctrl-pos">+ ctrl</span>'
          : ef.role === "negative_control"
          ? '<span class="ctrl-tag ctrl-neg">− ctrl</span>'
          : "";
      return `
        <div class="wb-row ${roleClass}" title="${escapeHtml(ef.label)}: ${ef.heat_beta_sd >= 0 ? "+" : ""}${ef.heat_beta_sd.toFixed(2)} SD [95% CI ${ef.heat_ci_low.toFixed(2)}, ${ef.heat_ci_high.toFixed(2)}]">
          <div class="wb-label">${escapeHtml(ef.label)}${tag}</div>
          <div class="wb-axis-wrap">
            <div class="wb-zero-line" style="left:${hZero}%"></div>
            <div class="wb-ci-bar" style="left:${left}%; width:${Math.max(1, right - left)}%"></div>
            <div class="wb-dot" style="left:${dot}%"></div>
          </div>
          <div class="wb-num">${ef.heat_beta_sd >= 0 ? "+" : ""}${ef.heat_beta_sd.toFixed(2)} SD</div>
        </div>
      `;
    })
    .join("");

  // Panel 2: Interruption rate beta in pp (range -2.8 to +6.2)
  const iMin = -2.8;
  const iMax = 6.2;
  const toIntPct = (v) => Math.max(0, Math.min(100, ((v - iMin) / (iMax - iMin)) * 100));
  const iZero = toIntPct(0);

  el.wbInterrChart.innerHTML = effects
    .map((ef) => {
      const left = toIntPct(ef.interr_ci_low);
      const right = toIntPct(ef.interr_ci_high);
      const dot = toIntPct(ef.interr_beta_pp);
      const roleClass =
        ef.interr_beta_pp < -0.5 ? "neg" : ef.role === "positive_control" ? "pos-ctrl" : "";
      return `
        <div class="wb-row ${roleClass}" title="${escapeHtml(ef.label)}: ${ef.interr_beta_pp >= 0 ? "+" : ""}${ef.interr_beta_pp.toFixed(2)} pp [95% CI ${ef.interr_ci_low.toFixed(2)}, ${ef.interr_ci_high.toFixed(2)}]">
          <div class="wb-label">${escapeHtml(ef.label)}</div>
          <div class="wb-axis-wrap">
            <div class="wb-zero-line" style="left:${iZero}%"></div>
            <div class="wb-ci-bar" style="left:${left}%; width:${Math.max(1, right - left)}%"></div>
            <div class="wb-dot" style="left:${dot}%"></div>
          </div>
          <div class="wb-num">${ef.interr_beta_pp >= 0 ? "+" : ""}${ef.interr_beta_pp.toFixed(2)} pp</div>
        </div>
      `;
    })
    .join("");
}

function updateWordCounter() {
  const words = el.speechInput.value.match(WORD_RE) || [];
  el.wordCounter.textContent = `${words.length} word${words.length === 1 ? "" : "s"}`;
}

function handleAnalyze() {
  if (!webModel) return;
  const text = el.speechInput.value.trim();
  if (text.length < 5) {
    el.speechInput.focus();
    return;
  }
  const parl = el.parliamentSelect.value;

  if (activeExample && text === activeExample.clean_text.trim() && parl === activeExample.source) {
    renderResult(buildCuratedResult(activeExample));
    return;
  }

  activeExample = null;
  renderExamplesList();
  const res = runBrowserInference(text, parl);
  renderResult(res);
}

function bindEvents() {
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      activeFilter = chip.dataset.filter;
      renderExamplesList();
    });
  });

  el.speechForm.addEventListener("submit", (e) => {
    e.preventDefault();
    handleAnalyze();
  });

  el.speechInput.addEventListener("input", () => {
    updateWordCounter();
    if (activeExample && el.speechInput.value.trim() !== activeExample.clean_text.trim()) {
      activeExample = null;
      renderExamplesList();
    }
  });

  el.speechInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      handleAnalyze();
    }
  });

  document.getElementById("btnPresetHot").addEventListener("click", () => {
    activeExample = null;
    el.parliamentSelect.value = PRESETS.hot.source;
    el.speechInput.value = PRESETS.hot.text;
    updateWordCounter();
    renderExamplesList();
    handleAnalyze();
  });

  document.getElementById("btnPresetCalm").addEventListener("click", () => {
    activeExample = null;
    el.parliamentSelect.value = PRESETS.calm.source;
    el.speechInput.value = PRESETS.calm.text;
    updateWordCounter();
    renderExamplesList();
    handleAnalyze();
  });

  document.getElementById("btnClear").addEventListener("click", () => {
    activeExample = null;
    el.speechInput.value = "";
    updateWordCounter();
    renderExamplesList();
    el.speechInput.focus();
  });

  el.toggleExtended.addEventListener("change", () => {
    if (lastResult) renderCategoryBars(lastResult);
  });

  // Temporal Valence x Arousal explorer events
  el.vaYearSlider.addEventListener("input", () => {
    if (el.vaWindowSelect.value === "all") {
      el.vaWindowSelect.value = "2";
    }
    renderVaTimeline();
  });

  el.vaWindowSelect.addEventListener("change", () => {
    if (el.vaWindowSelect.value === "all") stopVaPlay();
    renderVaTimeline();
  });

  el.vaParlSelect.addEventListener("change", () => renderVaTimeline());

  el.vaResetCatBtn.addEventListener("click", () => {
    vaSelectedCat = null;
    renderVaTimeline();
  });

  el.vaPlayBtn.addEventListener("click", () => {
    if (vaPlayTimer) {
      stopVaPlay();
    } else {
      startVaPlay();
    }
  });

  el.vaCanvas.addEventListener("mousemove", handleVaHover);
  el.vaCanvas.addEventListener("mouseleave", () => el.vaTooltip.classList.add("hidden"));
}

function stopVaPlay() {
  if (vaPlayTimer) {
    clearInterval(vaPlayTimer);
    vaPlayTimer = null;
  }
  el.vaPlayBtn.textContent = "▶ Play";
}

function startVaPlay() {
  if (!vaTimeline) return;
  if (el.vaWindowSelect.value === "all") {
    el.vaWindowSelect.value = "2";
  }
  const minY = vaTimeline.min_year;
  const maxY = vaTimeline.max_year;
  if (Number(el.vaYearSlider.value) >= maxY) {
    el.vaYearSlider.value = String(minY);
  }
  el.vaPlayBtn.textContent = "⏸ Pause";
  renderVaTimeline();
  vaPlayTimer = setInterval(() => {
    const cur = Number(el.vaYearSlider.value);
    if (cur >= maxY) {
      stopVaPlay();
      return;
    }
    el.vaYearSlider.value = String(cur + 1);
    renderVaTimeline();
  }, 420);
}

function renderVaTimeline() {
  if (!vaTimeline || !el.vaCanvas) return;

  const year = Number(el.vaYearSlider.value);
  const winMode = el.vaWindowSelect.value;
  const parlVal = el.vaParlSelect.value;
  const parlFilterIdx = parlVal === "all" ? -1 : vaTimeline.parliaments.indexOf(parlVal);

  if (winMode === "all") {
    el.vaYearBadge.textContent = `${vaTimeline.min_year}–${vaTimeline.max_year}`;
  } else if (winMode === "cumul") {
    el.vaYearBadge.textContent = `≤ ${year}`;
  } else if (winMode === "2") {
    const lo = Math.max(vaTimeline.min_year, year - 2);
    const hi = Math.min(vaTimeline.max_year, year + 2);
    el.vaYearBadge.textContent = `${lo}–${hi}`;
  } else {
    el.vaYearBadge.textContent = String(year);
  }

  const bgPts = [];
  const fgPts = [];
  const catCounts = new Array(vaTimeline.categories.length).fill(0);
  let sumHeat = 0;
  let sumBgV = 0, sumBgA = 0, sumFgV = 0, sumFgA = 0;

  for (const pt of vaTimeline.points) {
    const [v, a, y, pIdx, cIdx, h] = pt;
    if (parlFilterIdx !== -1 && pIdx !== parlFilterIdx) continue;
    if (winMode === "0" && y !== year) continue;
    if (winMode === "2" && Math.abs(y - year) > 2) continue;
    if (winMode === "cumul" && y > year) continue;

    catCounts[cIdx]++;
    sumHeat += h;
    if (cIdx === 0) {
      bgPts.push(pt);
      sumBgV += v;
      sumBgA += a;
    } else {
      fgPts.push(pt);
      sumFgV += v;
      sumFgA += a;
    }
  }

  const totalN = bgPts.length + fgPts.length;
  el.vaCountVal.textContent = totalN.toLocaleString("en-US");
  el.vaRateVal.textContent = totalN > 0 ? `${((100 * fgPts.length) / totalN).toFixed(1)}%` : "—";
  const meanH = totalN > 0 ? sumHeat / totalN : 0;
  el.vaHeatVal.textContent = totalN > 0 ? `${meanH >= 0 ? "+" : ""}${meanH.toFixed(3)}` : "—";

  const canvas = el.vaCanvas;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = 780;
  const cssH = 500;
  if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const padL = 54, padR = 22, padT = 22, padB = 46;
  const plotW = cssW - padL - padR;
  const plotH = cssH - padT - padB;
  const toX = (v) => padL + v * plotW;
  const toY = (a) => padT + (1 - a) * plotH;

  // Hot upper-left quadrant tint
  ctx.fillStyle = "rgba(200, 62, 59, 0.035)";
  ctx.fillRect(toX(0), toY(1), plotW * 0.5, plotH * 0.5);

  // Grid & ticks
  ctx.strokeStyle = "#e8e5de";
  ctx.lineWidth = 1;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#556173";
  for (let i = 0; i <= 5; i++) {
    const val = i * 0.2;
    const gx = toX(val);
    const gy = toY(val);
    ctx.beginPath();
    ctx.moveTo(gx, padT);
    ctx.lineTo(gx, padT + plotH);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + plotW, gy);
    ctx.stroke();

    ctx.textAlign = "center";
    ctx.fillText(val.toFixed(1), gx, padT + plotH + 17);
    ctx.textAlign = "right";
    ctx.fillText(val.toFixed(1), padL - 8, gy + 4);
  }

  // Dashed 0.5 reference lines
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "#9aa3b2";
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.moveTo(toX(0.5), padT);
  ctx.lineTo(toX(0.5), padT + plotH);
  ctx.moveTo(padL, toY(0.5));
  ctx.lineTo(padL + plotW, toY(0.5));
  ctx.stroke();
  ctx.restore();

  // Quadrant label
  ctx.font = "600 11px Inter, sans-serif";
  ctx.fillStyle = "rgba(200, 62, 59, 0.55)";
  ctx.textAlign = "left";
  ctx.fillText("HOT QUADRANT (low valence · high arousal)", padL + 8, padT + 16);

  // Axis labels
  ctx.fillStyle = "#132238";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Estimated Valence (est_V)", padL + plotW / 2, cssH - 10);
  ctx.save();
  ctx.translate(16, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Estimated Arousal (est_A)", 0, 0);
  ctx.restore();

  // 1. Background grey non-fallacious points
  const bgAlpha = winMode === "all" ? 0.22 : 0.32;
  const bgRadius = winMode === "all" ? 2.1 : 2.8;
  ctx.fillStyle = vaSelectedCat !== null && vaSelectedCat !== 0 ? "rgba(207,207,207,0.14)" : `rgba(185,185,185,${bgAlpha})`;
  for (const pt of bgPts) {
    ctx.beginPath();
    ctx.arc(toX(pt[0]), toY(pt[1]), bgRadius, 0, Math.PI * 2);
    ctx.fill();
  }

  // 2. Foreground colored fallacious points
  vaVisibleForeground = [];
  const fgRadius = winMode === "all" ? 3.2 : 4.6;
  for (const pt of fgPts) {
    const cIdx = pt[4];
    const x = toX(pt[0]);
    const y = toY(pt[1]);
    const isDim = vaSelectedCat !== null && vaSelectedCat !== cIdx;
    ctx.globalAlpha = isDim ? 0.12 : 0.88;
    ctx.fillStyle = VA_PALETTE_LIST[cIdx] || "#E41A1C";
    ctx.beginPath();
    ctx.arc(x, y, isDim ? fgRadius * 0.72 : fgRadius, 0, Math.PI * 2);
    ctx.fill();
    if (!isDim) {
      vaVisibleForeground.push({ x, y, pt });
    }
  }
  ctx.globalAlpha = 1.0;

  // 3. Centroids (grey X for non-fallacious, black X for fallacious)
  const drawCross = (cx, cy, color) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(-6, -6); ctx.lineTo(6, 6);
    ctx.moveTo(6, -6); ctx.lineTo(-6, 6);
    ctx.stroke();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(-6, -6); ctx.lineTo(6, 6);
    ctx.moveTo(6, -6); ctx.lineTo(-6, 6);
    ctx.stroke();
    ctx.restore();
  };
  if (bgPts.length > 0) drawCross(toX(sumBgV / bgPts.length), toY(sumBgA / bgPts.length), "#555555");
  if (fgPts.length > 0) drawCross(toX(sumFgV / fgPts.length), toY(sumFgA / fgPts.length), "#111111");

  renderVaLegend(catCounts);
}

function renderVaLegend(catCounts) {
  el.vaLegendList.innerHTML = vaTimeline.categories
    .map((lbl, idx) => {
      const isAct = vaSelectedCat === idx;
      const isDim = vaSelectedCat !== null && vaSelectedCat !== idx;
      return `
        <button type="button" class="va-leg-item ${isAct ? "active" : ""} ${isDim ? "dimmed" : ""}" data-cat="${idx}">
          <span class="va-leg-left">
            <span class="cat-dot" style="background:${VA_PALETTE_LIST[idx]}"></span>
            <span>${escapeHtml(lbl)}</span>
          </span>
          <span class="va-leg-cnt">${catCounts[idx]}</span>
        </button>
      `;
    })
    .join("");

  el.vaLegendList.querySelectorAll(".va-leg-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.cat);
      vaSelectedCat = vaSelectedCat === idx ? null : idx;
      renderVaTimeline();
    });
  });
}

function handleVaHover(evt) {
  if (!vaTimeline || vaVisibleForeground.length === 0) return;
  const rect = el.vaCanvas.getBoundingClientRect();
  const scaleX = 780 / rect.width;
  const scaleY = 500 / rect.height;
  const mx = (evt.clientX - rect.left) * scaleX;
  const my = (evt.clientY - rect.top) * scaleY;

  let nearest = null;
  let bestD2 = 144;
  for (const item of vaVisibleForeground) {
    const dx = item.x - mx;
    const dy = item.y - my;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2) {
      bestD2 = d2;
      nearest = item;
    }
  }

  if (!nearest) {
    el.vaTooltip.classList.add("hidden");
    return;
  }

  const [v, a, y, pIdx, cIdx, h] = nearest.pt;
  const parlName = PARL_NAMES[vaTimeline.parliaments[pIdx]] || vaTimeline.parliaments[pIdx];
  const catName = vaTimeline.categories[cIdx];
  el.vaTooltip.innerHTML =
    `<strong>${escapeHtml(catName)}</strong><br/>` +
    `${escapeHtml(parlName)} · ${y}<br/>` +
    `est_V = ${v.toFixed(2)} · est_A = ${a.toFixed(2)} · heat = ${h >= 0 ? "+" : ""}${h.toFixed(2)}`;
  el.vaTooltip.style.left = `${Math.min(rect.width - 210, Math.max(8, evt.clientX - rect.left + 12))}px`;
  el.vaTooltip.style.top = `${Math.max(8, evt.clientY - rect.top - 52)}px`;
  el.vaTooltip.classList.remove("hidden");
}

async function init() {
  bindEvents();
  try {
    const [modelResp, exResp, tlResp] = await Promise.all([
      fetch("./data/web_model.json"),
      fetch("./data/examples.json"),
      fetch("./data/va_timeline.json"),
    ]);
    if (!modelResp.ok || !exResp.ok || !tlResp.ok) {
      throw new Error(`HTTP ${modelResp.status} / ${exResp.status} / ${tlResp.status}`);
    }
    webModel = await modelResp.json();
    examplesData = await exResp.json();
    vaTimeline = await tlResp.json();

    vocabMap = new Map();
    webModel.tfidf.vocab.forEach((term, idx) => vocabMap.set(term, idx));

    el.vaYearSlider.min = String(vaTimeline.min_year);
    el.vaYearSlider.max = String(vaTimeline.max_year);
    el.vaYearSlider.value = "2013";

    renderWhiteBookCharts();
    renderExamplesList();
    renderVaTimeline();

    if (examplesData.length > 0) {
      selectCuratedExample(examplesData[0]);
    }
  } catch (err) {
    el.modeBadge.className = "mode-badge pill-danger";
    el.modeBadge.textContent = "Load error — serve via HTTP (e.g., GitHub Pages or python -m http.server)";
    console.error("Failed to initialize demo:", err);
  }
}

init();
