// Offline mode for the Sustainable AI GUI.
// The five sample prompts replay real outputs of src/optimization/recommender.py
// (recorded with the trained models). Any other prompt gets an illustrative
// estimate from a simple heuristic, and the page says so.
window.MockAPI = (() => {
  const normal = 'Could you please explain in detail how a car engine works?';
  const creative = 'Write a short story about a robot who learns to paint.';
  const extract = 'Extract the year from this text.\n\nThe company was founded in 1998 in Paris.';
  const passage = 'The research team studied how buildings use energy throughout the day. Sensors recorded changes in lighting, temperature and occupancy. The team compared weekday patterns with weekend readings and published a summary for the community.';
  const vocabulary = passage.split(' ');
  const anomaly = Array.from({length:3599}, (_,i) => vocabulary[i % vocabulary.length]).join(' ') + '\n\nSummarize the text above.';
  const anomalyJoined = anomaly.replace('\n\nSummarize', ' Summarize');
  const short = 'Explain how a car engine works?';
  const L3 = '\n\nAnswer briefly, in at most three sentences.';
  const L12 = '\n\nPlease answer as briefly as possible, in one or two sentences.';
  const L1 = '\n\nAnswer in one sentence.';
  const examples = {normal, creative, extract, anomaly, custom:normal};

  // Recorded responses, keyed by model size and exact prompt text.
  const recorded = new Map();
  const key = (n,prompt) => Math.round(n)+'\u0000'+prompt;
  const withUnits = e => ({...e, pred_energy_mwh:e.pred_energy_j/3.6, pred_energy_kwh:e.pred_energy_j/3.6e6});
  function add(prompt,n,estimate,suggestions) {
    const entry = recorded.get(key(n,prompt)) || {};
    entry.estimate = withUnits(estimate);
    if (suggestions) entry.suggestions = suggestions.map(([p,pred_energy_j,saving_pct,similarity]) =>
      ({prompt:p,pred_energy_j,saving_pct,similarity}));
    recorded.set(key(n,prompt), entry);
  }
  add(normal,1543714304,{"pred_output_tokens": 357.1, "j_per_token": 2.5896, "pred_energy_j": 924.68, "is_anomaly": false, "high_energy": false, "model_extrapolated": false, "reasons": []},[
    [short+L3,87.16,90.6,0.859],
    [normal+L3,98.27,89.4,0.89],
    [short+L12,101.93,89.0,0.922],
  ]);
  add(short+L3,1543714304,{"pred_output_tokens": 33.7, "j_per_token": 2.5896, "pred_energy_j": 87.16, "is_anomaly": false, "high_energy": false, "model_extrapolated": false, "reasons": []});
  add(normal+L3,1543714304,{"pred_output_tokens": 37.9, "j_per_token": 2.5896, "pred_energy_j": 98.27, "is_anomaly": false, "high_energy": false, "model_extrapolated": false, "reasons": []});
  add(short+L12,1543714304,{"pred_output_tokens": 39.4, "j_per_token": 2.5896, "pred_energy_j": 101.93, "is_anomaly": false, "high_energy": false, "model_extrapolated": false, "reasons": []});
  add(creative,3085938688,{"pred_output_tokens": 323.4, "j_per_token": 4.2369, "pred_energy_j": 1370.32, "is_anomaly": false, "high_energy": false, "model_extrapolated": false, "reasons": []},[
    [creative+L3,158.04,88.5,0.947],
    [creative+L12,185.46,86.5,0.956],
    [creative+L1,282.22,79.4,0.957],
  ]);
  add(creative+L3,3085938688,{"pred_output_tokens": 37.3, "j_per_token": 4.2369, "pred_energy_j": 158.04, "is_anomaly": false, "high_energy": false, "model_extrapolated": false, "reasons": []});
  add(creative+L12,3085938688,{"pred_output_tokens": 43.8, "j_per_token": 4.2369, "pred_energy_j": 185.46, "is_anomaly": false, "high_energy": false, "model_extrapolated": false, "reasons": []});
  add(creative+L1,3085938688,{"pred_output_tokens": 66.6, "j_per_token": 4.2369, "pred_energy_j": 282.22, "is_anomaly": false, "high_energy": false, "model_extrapolated": false, "reasons": []});
  add(extract,1543714304,{"pred_output_tokens": 35.3, "j_per_token": 2.5896, "pred_energy_j": 91.52, "is_anomaly": false, "high_energy": false, "model_extrapolated": false, "reasons": []},[
  ]);
  add(anomaly,1543714304,{"pred_output_tokens": 645.6, "j_per_token": 2.5896, "pred_energy_j": 1671.75, "is_anomaly": true, "high_energy": true, "model_extrapolated": false, "reasons": ["prompt length (words) is 3,603: more than any normal prompt (max 475)", "items listed in the prompt is 106: more than any normal prompt (max 13)", "vocabulary variety is 0.01: lower than 100.0% of normal prompts", "input tokens is 4,059: more than any normal prompt (max 814)", "predicted answer length (tokens) is 646: more than any normal prompt (max 519)"]},[
    [anomaly+L3,374.79,77.6,1.0],
    [anomalyJoined+L3,417.81,75.0,1.0],
    [anomaly+L12,443.58,73.5,1.0],
  ]);
  add(anomaly+L3,1543714304,{"pred_output_tokens": 144.7, "j_per_token": 2.5896, "pred_energy_j": 374.79, "is_anomaly": true, "high_energy": false, "model_extrapolated": false, "reasons": ["prompt length (words) is 3,610: more than any normal prompt (max 475)", "items listed in the prompt is 107: more than any normal prompt (max 13)", "vocabulary variety is 0.01: lower than 100.0% of normal prompts", "input tokens is 4,068: more than any normal prompt (max 814)"]});
  add(anomalyJoined+L3,1543714304,{"pred_output_tokens": 161.3, "j_per_token": 2.5896, "pred_energy_j": 417.81, "is_anomaly": true, "high_energy": false, "model_extrapolated": false, "reasons": ["prompt length (words) is 3,610: more than any normal prompt (max 475)", "items listed in the prompt is 107: more than any normal prompt (max 13)", "vocabulary variety is 0.01: lower than 100.0% of normal prompts", "input tokens is 4,067: more than any normal prompt (max 814)"]});
  add(anomaly+L12,1543714304,{"pred_output_tokens": 171.3, "j_per_token": 2.5896, "pred_energy_j": 443.58, "is_anomaly": true, "high_energy": false, "model_extrapolated": false, "reasons": ["prompt length (words) is 3,614: more than any normal prompt (max 475)", "items listed in the prompt is 107: more than any normal prompt (max 13)", "vocabulary variety is 0.01: lower than 100.0% of normal prompts", "input tokens is 4,072: more than any normal prompt (max 814)"]});
  add(normal,7000000000,{"pred_output_tokens": 413.2, "j_per_token": 7.5837, "pred_energy_j": 3133.53, "is_anomaly": false, "high_energy": true, "model_extrapolated": true, "reasons": ["model size 7.0B is outside the measured range (0.5B to 3.1B): energy per token comes from the fitted law"]},[
    [short+L3,254.29,91.9,0.859],
    [normal+L3,297.88,90.5,0.89],
    [short+L12,300.52,90.4,0.922],
  ]);
  add(short+L3,7000000000,{"pred_output_tokens": 33.5, "j_per_token": 7.5837, "pred_energy_j": 254.29, "is_anomaly": false, "high_energy": false, "model_extrapolated": true, "reasons": ["model size 7.0B is outside the measured range (0.5B to 3.1B): energy per token comes from the fitted law"]});
  add(normal+L3,7000000000,{"pred_output_tokens": 39.3, "j_per_token": 7.5837, "pred_energy_j": 297.88, "is_anomaly": false, "high_energy": false, "model_extrapolated": true, "reasons": ["model size 7.0B is outside the measured range (0.5B to 3.1B): energy per token comes from the fitted law"]});
  add(short+L12,7000000000,{"pred_output_tokens": 39.6, "j_per_token": 7.5837, "pred_energy_j": 300.52, "is_anomaly": false, "high_energy": false, "model_extrapolated": true, "reasons": ["model size 7.0B is outside the measured range (0.5B to 3.1B): energy per token comes from the fitted law"]});

  // Illustrative fallback for prompts that were not recorded.
  const MEASURED = {494032768:1.1522, 1543714304:2.5896, 3085938688:4.2369};
  const HIGH_TOKENS = 381.3;   // detector: 95th percentile of predicted answer length
  const MAX_TOKENS = 519;      // longest predicted answer among normal prompts
  const MAX_WORDS = 475;       // longest normal prompt
  const round = (n,d=1) => Math.round(n*10**d)/10**d;
  const wordCount = text => text.trim().match(/\S+/gu)?.length || 0;
  const brief = /at most three sentences|one or two sentences|in one sentence|in a single word|only the year|briefly/i;
  const rate = n => MEASURED[n] ?? 7.624e-7*n**0.7108;
  const sizeLabel = n => (n/1e9).toFixed(1)+'B';

  function guess({prompt,n_params}) {
    const words = wordCount(prompt);
    const tokens = brief.test(prompt) ? 38 : /story|essay|poem|detail/i.test(prompt) ? 330
      : /extract|which|who|when|what year|name the/i.test(prompt) ? 40 : 260;
    const j_per_token = round(rate(n_params),4);
    const reasons = [];
    const model_extrapolated = n_params < 494032768 || n_params > 3085938688;
    if (words > MAX_WORDS) reasons.push(`prompt length (words) is ${words.toLocaleString('en-US')}: more than any normal prompt (max ${MAX_WORDS})`);
    if (model_extrapolated) reasons.push(`model size ${sizeLabel(n_params)} is outside the measured range (0.5B to 3.1B): energy per token comes from the fitted law`);
    return withUnits({pred_output_tokens:tokens, j_per_token, pred_energy_j:round(tokens*j_per_token,2),
      is_anomaly:words > MAX_WORDS || tokens > MAX_TOKENS, high_energy:tokens > HIGH_TOKENS,
      model_extrapolated, reasons});
  }

  function estimate(body) {
    return recorded.get(key(body.n_params,body.prompt))?.estimate || guess(body);
  }

  function recommend(body) {
    const hit = recorded.get(key(body.n_params,body.prompt));
    if (hit?.suggestions) return hit.suggestions;
    const before = estimate(body);
    if (before.pred_output_tokens < 100 || brief.test(body.prompt)) return [];
    const after = estimate({...body, prompt:body.prompt+L3}).pred_energy_j;
    const saving = round(100*(1-after/before.pred_energy_j));
    return saving >= 20 ? [{prompt:body.prompt+L3, pred_energy_j:after, saving_pct:saving, similarity:0.9}] : [];
  }

  // The first call imitates model loading. capture=1 (screenshots) answers at once.
  const instant = new URLSearchParams(location.search).get('capture') === '1';
  let cold = true;
  async function post(route,body,forceCold=false) {
    const delay = instant ? 0 : cold || forceCold ? 5000 : 600;
    cold = false;
    if (delay) await new Promise(resolve => setTimeout(resolve,delay));
    if (route==='estimate') return estimate(body);
    if (route==='recommend') return {suggestions:recommend(body)};
    return {ok:true};
  }
  return {post, examples, wordCount, get cold(){return cold}};
})();
