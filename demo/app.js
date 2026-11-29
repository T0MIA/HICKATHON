/* Hemicycle Heat — Client-side parliamentary fallacy & heat analyzer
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
    heatBeta: "+1,38 SD",
    interrBeta: "+1,12 pp",
    mechanism:
      "attaque personnelle, procès d'intention ou mise en cause de la bonne foi de l'adversaire plutôt que de ses arguments",
    audienceEffect:
      "C'est le premier déclencheur de chaleur émotionnelle de notre corpus (+1,38 SD après contrôles) et un facteur direct d'interruptions (+1,12 pp) : l'attaque frontale pousse l'adversaire sur la défensive et mobilise bruyamment son propre camp.",
    tip:
      "Recentrer la critique sur les effets mesurables du texte ou du dispositif débattu plutôt que sur les intentions ou la crédibilité personnelle des collègues.",
  },
  fallacy_appel_emotion: {
    label: "Appel à l'émotion",
    color: "#FF7F00",
    markClass: "cat-emotion",
    core: true,
    heatBeta: "+1,02 SD",
    interrBeta: "+0,07 pp",
    mechanism:
      "dramatisation affective (peur, indignation, tragédie) prenant le pas sur l'argumentation factuelle",
    audienceEffect:
      "Contrôle positif de notre étude (+1,02 SD de chaleur émotionnelle) : comme le montrent Osnabrügge et al. (2021), la rhétorique émotive est mobilisée stratégiquement pour capter l'attention de la salle et de l'audience médiatique.",
    tip:
      "Conserver la légitimité du constat humain tout en l'adossant à un chiffrage vérifiable ou une proposition d'amendement concrète.",
  },
  fallacy_slogan: {
    label: "Slogan / formule choc",
    color: "#BE185D",
    markClass: "cat-slogan",
    core: true,
    heatBeta: "+0,80 SD",
    interrBeta: "+2,29 pp",
    mechanism:
      "formule toute faite, contraste binaire ou injonction mobilisatrice court-circuitant la nuance",
    audienceEffect:
      "Dans nos régressions, le slogan est associé à la plus forte hausse ponctuelle de réactions explicites (+2,29 pp) et a quasi triplé depuis 2000 : Heritage & Greatbatch (1986) montrent que ces formats brefs déclenchent mécaniquement les applaudissements.",
    tip:
      "Compléter la formule d'accroche par le raisonnement causal ou budgétaire qui la justifie.",
  },
  fallacy_fausse_cause: {
    label: "Fausse cause",
    color: "#66A61E",
    markClass: "",
    core: true,
    heatBeta: "+0,64 SD",
    interrBeta: "−1,16 pp",
    mechanism:
      "raccourci causal attribuant un phénomène complexe à une unique cause sans démonstration",
    audienceEffect:
      "Élève la chaleur (+0,64 SD) par la simplification polémique, mais reste sur le terrain des politiques publiques et déclenche moins de chahut immédiat que l'ad hominem.",
    tip:
      "Expliciter le mécanisme de causalité et reconnaître les facteurs confondants avant de défendre votre levier principal.",
  },
  fallacy_pente_glissante: {
    label: "Pente glissante",
    color: "#A65628",
    markClass: "",
    core: true,
    heatBeta: "+0,52 SD",
    interrBeta: "−0,14 pp",
    mechanism:
      "enchaînement catastrophiste supposant qu'une mesure entraînera inévitablement des dérives extrêmes",
    audienceEffect:
      "L'effet sur la chaleur reste significatif (+0,52 SD), mais c'est la catégorie de Goffredo et al. la moins inflammable sur les interruptions : l'extrapolation agace davantage qu'elle ne bloque la séance.",
    tip:
      "Pointer le garde-fou juridique précis qui manque dans l'article débattu plutôt que d'invoquer un scénario extrême hypothétique.",
  },
  fallacy_appel_autorite: {
    label: "Appel à l'autorité",
    color: "#0F766E",
    markClass: "cat-control",
    core: true,
    heatBeta: "+0,77 SD",
    interrBeta: "−0,99 pp",
    mechanism:
      "invocation d'une autorité, d'une règle ou d'une institution pour clore le débat sans démontrer le fond",
    audienceEffect:
      "Contrôle négatif de notre étude : contrairement à l'ad hominem ou au slogan, l'appel à l'autorité est associé à une baisse significative des interruptions (−0,99 pp, p = 0,003). Il refroidit plutôt le débat.",
    tip:
      "Citer les éléments précis de l'expertise ou du règlement invoqué pour nourrir le fond de la délibération.",
  },
  fallacy_homme_de_paille: {
    label: "Homme de paille",
    color: "#984EA3",
    markClass: "",
    core: false,
    mechanism: "caricature ou déformation de la position de l'adversaire pour la réfuter plus facilement",
  },
  fallacy_generalisation_hative: {
    label: "Généralisation hâtive",
    color: "#377EB8",
    markClass: "",
    core: false,
    mechanism: "extrapolation d'un cas isolé ou d'une anecdote à toute une catégorie ou politique",
  },
  fallacy_tu_quoque: {
    label: "Tu quoque / Hypocrisie",
    color: "#4DAF4A",
    markClass: "",
    core: false,
    mechanism: "rejet d'un argument en accusant l'interlocuteur d'incohérence ou d'hypocrisie passée",
  },
  fallacy_faux_dilemme: {
    label: "Faux dilemme",
    color: "#1B9E77",
    markClass: "",
    core: false,
    mechanism: "réduction artificielle du débat à deux options extrêmes en occultant les alternatives",
  },
  fallacy_appel_popularite: {
    label: "Appel à la popularité",
    color: "#E6AB02",
    markClass: "",
    core: false,
    mechanism: "invocation d'un consensus supposé (« tous les Français savent... ») en guise de preuve",
  },
  fallacy_autre: {
    label: "Autre sophisme",
    color: "#555555",
    markClass: "",
    core: false,
    mechanism: "procédé rhétorique contestable (ironie mordante, diversion ou glissement de sujet)",
  },
};

const PARL_NAMES = {
  assemblee: "Assemblée nationale (FR)",
  senat: "Sénat (FR)",
  uk_commons: "House of Commons (UK)",
  us_congress: "US Congress (US)",
};

const PRESETS = {
  hot: {
    source: "assemblee",
    text:
      "Monsieur le ministre, cela suffit ! Votre seul objectif avec ce texte est d'écraser les familles modestes et de détruire nos services publics. " +
      "Comment pouvez-vous oser nous donner des leçons de responsabilité alors que votre propre politique est un échec catastrophique depuis trois ans ? " +
      "Si nous votons cet article aujourd'hui, demain ce seront nos hôpitaux et nos écoles qui disparaîtront !",
  },
  calm: {
    source: "senat",
    text:
      "Monsieur le président, madame la ministre, cet amendement propose d'évaluer chaque année l'impact budgétaire du dispositif dans les territoires ruraux. " +
      "Les auditions conduites par la commission montrent que le taux de recours varie fortement selon la taille des communes. " +
      "Un rapport d'évaluation remis au Parlement avant le prochain projet de loi de finances permettra d'ajuster les critères d'éligibilité sur la base de données partagées.",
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
let activeExample = null;
let activeFilter = "all";
let lastResult = null;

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
  let bestScore = -Infinity;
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
    bestScore = scored[0].pFall;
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
    triggerTerms,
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
  triggerTerms,
}) {
  const domMeta = CATEGORY_META[dominantCat] || CATEGORY_META.fallacy_ad_hominem;
  const signals = [];
  if (rawStats.secondPersCount >= 2) {
    signals.push(`adresse directe en 2e personne (${rawStats.secondPersCount} occurrences « vous/you »)`);
  }
  if (rawStats.excl > 0) {
    signals.push(`ponctuation exclamative (${rawStats.excl} « ! »)`);
  }
  if (rawStats.confrontCount > 0) {
    signals.push(`lexique de confrontation (${rawStats.confrontCount} marqueurs)`);
  }
  if (rawStats.emotCount > 0) {
    signals.push(`vocabulaire dramatique (${rawStats.emotCount} marqueurs)`);
  }
  if (rawStats.sloganCount > 0) {
    signals.push("formule mobilisatrice / injonctive");
  }
  const signalText =
    signals.length > 0
      ? `Signaux linguistiques détectés : ${signals.join(", ")}.`
      : "Aucun marqueur lexical agressif isolé ; le score provient de la combinaison des n-grammes et de la structure du texte.";

  if (!fallFlag && fallProba < 0.42) {
    const heatComment =
      predHeatSd >= 1.0
        ? `La chaleur émotionnelle reste soutenue (${predHeat >= 0 ? "+" : ""}${predHeat.toFixed(2)}, ${predHeatSd >= 0 ? "+" : ""}${predHeatSd.toFixed(2)} SD), ce qui reflète un sujet engagé ou grave plutôt qu'un procédé fallacieux.`
        : `La chaleur émotionnelle estimée est modérée (${predHeat >= 0 ? "+" : ""}${predHeat.toFixed(2)}, ${predHeatSd >= 0 ? "+" : ""}${predHeatSd.toFixed(2)} SD), dans le registre habituel des interventions argumentées.`;
    return {
      sourceLabel: "Interprétation dynamique (modèle CPU navigateur)",
      whyFlagged: `Aucun raisonnement potentiellement fallacieux au-dessus du seuil d'alerte (probabilité = ${(fallProba * 100).toFixed(0)} %). ${signalText}`,
      whyBoils: `${heatComment} Le risque de chahut ou d'interruption estimé reste contenu (audience reaction score = ${predReaction >= 0 ? "+" : ""}${predReaction.toFixed(2)} SD intra-parlement).`,
      tip:
        "Le propos reste centré sur le fond sans attaque ad hominem ni caricature manifeste : bonne base pour un débat parlementaire constructif.",
      refs: "Modèle texte-natif src/task2_fall (ROC-AUC 0,873) · White Book Groupe 33",
    };
  }

  const activeNames = (flaggedCats.length ? flaggedCats : [dominantCat])
    .slice(0, 3)
    .map((k) => CATEGORY_META[k]?.label || k)
    .join(", ");
  const snippet = bestSentence ? `« ${bestSentence.slice(0, 150)}${bestSentence.length > 150 ? "…" : ""} »` : "le passage surligné";

  return {
    sourceLabel: "Interprétation dynamique (modèle CPU navigateur)",
    whyFlagged:
      `Catégorie(s) principale(s) détectée(s) : ${activeNames}. Le modèle repère en priorité ${snippet} ` +
      `car il présente les traits typiques de ${domMeta.label.toLowerCase()} (${domMeta.mechanism}). ${signalText}`,
    whyBoils:
      `${domMeta.audienceEffect || "Ce type de procédé rhétorique tend à polariser l'hémicycle et à élever la tension du débat."} ` +
      `Sur ce texte, la chaleur estimée atteint ${predHeat >= 0 ? "+" : ""}${predHeat.toFixed(2)} (${predHeatSd >= 0 ? "+" : ""}${predHeatSd.toFixed(2)} SD) ` +
      `et le score de réaction d'audience est de ${predReaction >= 0 ? "+" : ""}${predReaction.toFixed(2)} SD par rapport à la moyenne de la chambre.`,
    tip:
      domMeta.tip ||
      "Appuyer la critique sur des faits ou effets mesurables du texte débattu afin de maintenir le débat sur le fond.",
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
    // Combine full 207-feature joblib model probabilities with observed enrichment metadata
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
      sourceLabel: `Interprétation experte · Discours #${example.id} (${example.date})`,
      whyFlagged: example.interpretation.why_flagged,
      whyBoils: example.interpretation.why_chamber_boils,
      tip: example.interpretation.pre_delivery_tip,
      refs: example.interpretation.literature_ref,
    },
    latencyMs: null,
  };
}

// Render highlighted speech with safe HTML escaping & inline passage mark + stage cues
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
      // Case-insensitive / trimmed prefix match fallback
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
    el.modeBadge.textContent = `Base sample_x_test_enriched · Modèle complet (207 features + TF-IDF) · ${PARL_NAMES[res.source]}`;
    el.latencyTag.textContent = `id=${res.example.id} · ${res.example.date}`;
  } else {
    el.modeBadge.className = "mode-badge mode-live";
    el.modeBadge.textContent = `Saisie libre · Modèle CPU navigateur (src/task2_fall) · ${PARL_NAMES[res.source]}`;
    el.latencyTag.textContent = `Inférence : ${res.latencyMs.toFixed(1)} ms`;
  }

  // KPI 1: Fallacy
  const pct = Math.round(res.fallacieuxProba * 100);
  el.fallacyProbVal.textContent = `${pct}%`;
  el.fallacyBar.style.width = `${Math.max(4, pct)}%`;
  if (res.fallacieuxFlag) {
    el.fallacyStatusPill.className = "status-pill pill-danger";
    el.fallacyStatusPill.textContent = "Signalé";
    el.fallacyBar.style.backgroundColor = "#c83e3b";
  } else if (res.fallacieuxProba >= 0.35) {
    el.fallacyStatusPill.className = "status-pill pill-warn";
    el.fallacyStatusPill.textContent = "Modéré";
    el.fallacyBar.style.backgroundColor = "#d97706";
  } else {
    el.fallacyStatusPill.className = "status-pill pill-safe";
    el.fallacyStatusPill.textContent = "Non signalé";
    el.fallacyBar.style.backgroundColor = "#15803d";
  }
  el.fallacySub.textContent =
    res.mode === "curated"
      ? `modèle complet (annoté : ${res.example.observed.fallacieux ? "oui" : "non"})`
      : `seuil F1 : ${Math.round(res.fallacieuxThreshold * 100)}%`;

  // KPI 2: Emotional Heat
  const displayHeat = res.mode === "curated" ? res.observedHeat : res.heat;
  const displayHeatSd = res.mode === "curated" ? res.observedHeatSd : res.heatSd;
  el.heatVal.textContent = `${displayHeat >= 0 ? "+" : ""}${displayHeat.toFixed(2)}`;
  el.heatSdVal.textContent =
    res.mode === "curated"
      ? `${displayHeatSd >= 0 ? "+" : ""}${displayHeatSd.toFixed(2)} SD · prédit ${res.heat >= 0 ? "+" : ""}${res.heat.toFixed(2)}`
      : `${displayHeatSd >= 0 ? "+" : ""}${displayHeatSd.toFixed(2)} SD (est_A − est_V)`;

  const heatPct = Math.max(4, Math.min(100, ((displayHeat + 0.65) / 1.55) * 100));
  el.heatBar.style.width = `${heatPct}%`;
  el.heatBar.style.backgroundColor = "rgba(19, 34, 56, 0.78)";
  if (displayHeatSd >= 1.6) {
    el.heatLevelPill.className = "status-pill pill-danger";
    el.heatLevelPill.textContent = "Très chaud";
  } else if (displayHeatSd >= 0.6) {
    el.heatLevelPill.className = "status-pill pill-warn";
    el.heatLevelPill.textContent = "Élevé";
  } else {
    el.heatLevelPill.className = "status-pill pill-calm";
    el.heatLevelPill.textContent = "Calme / modéré";
  }

  // KPI 3: Audience Reaction Score
  el.reactionVal.textContent = `${res.reactionScore >= 0 ? "+" : ""}${res.reactionScore.toFixed(2)} SD`;
  const reactPct = Math.max(6, Math.min(100, ((res.reactionScore + 0.6) / 2.2) * 100));
  el.reactionBar.style.width = `${reactPct}%`;
  if (res.observedReactionCue === 1) {
    el.reactionLevelPill.className = "status-pill pill-danger";
    el.reactionLevelPill.textContent = "Réaction observée";
    el.reactionBar.style.backgroundColor = "#c83e3b";
    el.reactionSub.textContent = "cue explicite dans le PV";
  } else if (res.reactionScore >= 0.35) {
    el.reactionLevelPill.className = "status-pill pill-warn";
    el.reactionLevelPill.textContent = "Risque élevé";
    el.reactionBar.style.backgroundColor = "#d97706";
    el.reactionSub.textContent = "au-dessus de la moyenne chambre";
  } else {
    el.reactionLevelPill.className = "status-pill pill-neutral";
    el.reactionLevelPill.textContent = "Standard";
    el.reactionBar.style.backgroundColor = "#1c3d6e";
    el.reactionSub.textContent = "standardisé dans la chambre";
  }

  // Highlighted passage
  el.highlightedText.innerHTML = renderHighlightedSpeech(
    res.text,
    res.highlightedPassage,
    res.highlightCategory
  );
  el.highlightMeta.textContent = res.highlightedPassage
    ? res.mode === "curated"
      ? "Passage annoté dans la base"
      : "Phrase la plus contributive au score"
    : "Aucun passage suspect au-dessus du seuil";

  if (res.triggerTerms && res.triggerTerms.length > 0 && (res.fallacieuxFlag || res.fallacieuxProba >= 0.35)) {
    el.triggerTokensRow.classList.remove("hidden");
    el.triggerTokensRow.innerHTML =
      `<span>Termes déclencheurs (poids positifs) :</span>` +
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
  el.interpRefs.textContent = `Références : ${res.interpretation.refs}`;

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
          <div class="cat-track" title="Probabilité : ${pct}% (seuil : ${thrPct}%)">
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

  // Panel 1: Heat beta in SD (range -0.1 to +1.7)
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
          ? '<span class="ctrl-tag ctrl-pos">ctrl +</span>'
          : ef.role === "negative_control"
          ? '<span class="ctrl-tag ctrl-neg">ctrl −</span>'
          : "";
      return `
        <div class="wb-row ${roleClass}" title="${escapeHtml(ef.label)} : ${ef.heat_beta_sd >= 0 ? "+" : ""}${ef.heat_beta_sd.toFixed(2)} SD [IC 95% ${ef.heat_ci_low.toFixed(2)}, ${ef.heat_ci_high.toFixed(2)}]">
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
        <div class="wb-row ${roleClass}" title="${escapeHtml(ef.label)} : ${ef.interr_beta_pp >= 0 ? "+" : ""}${ef.interr_beta_pp.toFixed(2)} pp [IC 95% ${ef.interr_ci_low.toFixed(2)}, ${ef.interr_ci_high.toFixed(2)}]">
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
  el.wordCounter.textContent = `${words.length} mot${words.length > 1 ? "s" : ""}`;
}

function handleAnalyze() {
  if (!webModel) return;
  const text = el.speechInput.value.trim();
  if (text.length < 5) {
    el.speechInput.focus();
    return;
  }
  const parl = el.parliamentSelect.value;

  // If text & parliament still match the selected curated example verbatim, show curated result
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
}

async function init() {
  bindEvents();
  try {
    const [modelResp, exResp] = await Promise.all([
      fetch("./data/web_model.json"),
      fetch("./data/examples.json"),
    ]);
    if (!modelResp.ok || !exResp.ok) {
      throw new Error(`HTTP ${modelResp.status} / ${exResp.status}`);
    }
    webModel = await modelResp.json();
    examplesData = await exResp.json();

    vocabMap = new Map();
    webModel.tfidf.vocab.forEach((term, idx) => vocabMap.set(term, idx));

    renderWhiteBookCharts();
    renderExamplesList();

    // Load the first flagship example immediately
    if (examplesData.length > 0) {
      selectCuratedExample(examplesData[0]);
    }
  } catch (err) {
    el.modeBadge.className = "mode-badge pill-danger";
    el.modeBadge.textContent = "Erreur de chargement — ouvrir via un serveur HTTP (ex: GitHub Pages ou python -m http.server)";
    console.error("Failed to initialize demo:", err);
  }
}

init();
