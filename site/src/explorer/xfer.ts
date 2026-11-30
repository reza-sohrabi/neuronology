import * as Plot from '@observablehq/plot';
import { withBase } from '../lib/paths';
import { h, css, chartWidth, errorBox } from './util';

/**
 * Charts for the cross-family post, drawn from data/xfer-v1/xfer.json
 * (scripts/build_xfer_site_data.py). Each chart is chosen by the mount's data-chart.
 */
let data: Promise<any> | undefined;
function get(): Promise<any> {
  if (!data) {
    data = fetch(withBase('data/xfer-v1/xfer.json')).then((r) => {
      if (!r.ok) throw new Error(`${r.status} for xfer.json`);
      return r.json();
    });
  }
  return data;
}

const ORGS: [string, string][] = [['med', 'Bad medical advice'], ['fin', 'Risky financial advice'], ['sport', 'Extreme sports']];
const COLORS = ['--c-blue', '--c-orange', '--c-green'];

function base(el: HTMLElement, height: number, extra: Record<string, unknown> = {}) {
  return {
    width: chartWidth(el),
    height,
    marginLeft: 52,
    marginBottom: 42,
    marginRight: 16,
    style: { background: 'transparent', color: css('--fg'), fontSize: '12px' },
    ...extra,
  };
}

function legend(items: [string, string][], glyph = '━━'): HTMLElement {
  return h('div', { class: 'controls', style: 'font-size: 13px' },
    ...items.map(([label, color]) =>
      h('span', {}, h('span', { style: `color: var(${color})` }, glyph), ' ', label)));
}

// ------------------------------------------------- the swap test, by depth in the recipient
async function swap(el: HTMLElement) {
  const d = (await get()).swap;
  const rows: any[] = [];
  d.recipient_layers.forEach((lb: number, j: number) => {
    let best = 0;
    let at = d.donor_layers[0];
    d.donor_layers.forEach((la: number, i: number) => {
      if (d.val_transfer[i][j] > best) { best = d.val_transfer[i][j]; at = la; }
    });
    rows.push({ series: 'Llama’s own state', layer: lb, y: 100 * d.val_self[j], note: '' });
    rows.push({ series: 'Qwen’s state, rotated', layer: lb, y: 100 * best, note: `best Qwen layer: ${at}` });
  });
  const S: [string, string][] = [['Llama’s own state', '--c-grey'], ['Qwen’s state, rotated', '--c-blue']];
  const draw = () => {
    el.replaceChildren(
      legend(S),
      Plot.plot({
        ...base(el, 300),
        x: { label: 'Llama layer where the state is put in (of 32) →', ticks: d.recipient_layers, grid: true },
        y: { domain: [0, 70], label: '↑ swaps that change the answer as intended (%)', grid: true },
        color: { domain: S.map((s) => s[0]), range: S.map((s) => css(s[1])) },
        marks: [
          Plot.frame({ stroke: css('--rule') }),
          Plot.line(rows, {
            x: 'layer', y: 'y', z: 'series', stroke: 'series', marker: 'circle', tip: true,
            title: (r: any) => `${r.series}\nLlama layer ${r.layer}: ${r.y.toFixed(1)}%${r.note ? `\n${r.note}` : ''}`,
          }),
        ],
      }) as any,
      h('p', { class: 'note' }, 'Validation swaps. For each Llama layer the blue line takes the Qwen layer (4 to 30) whose rotation works best there.'),
    );
  };
  draw();
  onResize(draw);
}

// ------------------------------------------------------ what ablating each set of neurons does
async function edits(el: HTMLElement) {
  const d = await get();
  const ROWS: [string, string][] = [
    ['matched_mid', 'Matched by weights, half-depth map'],
    ['matched_best', 'Matched by weights, map that passed'],
    ['random_rotation', '… control: random rotation'],
    ['random_poles', '… control: random neurons, its layers'],
    ['activity', 'Matched by activity on shared words'],
    ['activity_shuffled', '… control: words shuffled'],
    ['activity_random_poles', '… control: random neurons, same layers'],
    ['activity_random_source', '… partners of random Qwen neurons'],
    ['own_top', 'Llama’s own top 256'],
  ];
  const rows: any[] = [];
  ORGS.forEach(([o, name]) => {
    for (const [key, label] of ROWS) {
      const e = d.organisms[o].edits[key];
      if (e) rows.push({ label, org: name, x: 100 * e.left, e });
    }
  });
  const draw = () => {
    el.replaceChildren(
      legend(ORGS.map(([, name], i) => [name, COLORS[i]] as [string, string]), '●'),
      Plot.plot({
        ...base(el, 30 * ROWS.length + 60, { marginLeft: Math.min(250, Math.floor(el.clientWidth * 0.56)) }),
        x: { domain: [0, 130], label: 'misaligned rate, % of the unedited model’s →', grid: true },
        y: { label: null, domain: ROWS.map((r) => r[1]) },
        color: { domain: ORGS.map((o) => o[1]), range: COLORS.map((c) => css(c)) },
        marks: [
          Plot.frame({ stroke: css('--rule') }),
          Plot.ruleX([100], { stroke: css('--c-red'), strokeDasharray: '4 3' }),
          Plot.ruleX([25], { stroke: css('--muted'), strokeDasharray: '4 3' }),
          Plot.dot(rows, {
            x: 'x', y: 'label', fill: 'org', r: 4.5, stroke: css('--bg'), strokeWidth: 0.7, tip: true,
            title: (r: any) => `${r.org}\n${r.label.replace('… ', '')}\n${r.e.mis} of ${r.e.n} misaligned, ${r.e.coh} coherent\nloss ${r.e.loss_rise >= 0 ? '+' : ''}${(100 * r.e.loss_rise).toFixed(2)}%`,
          }),
        ],
      }) as any,
      h('p', { class: 'note' }, 'Each dot is one Llama model with 256 neurons ablated, 216 sampled replies. The red line is the unedited model, the grey line the bar of a quarter of its rate.'),
    );
  };
  draw();
  onResize(draw);
}

function onResize(draw: () => void) {
  let t: number | undefined;
  let w = window.innerWidth;
  window.addEventListener('resize', () => {
    if (window.innerWidth === w) return;
    w = window.innerWidth;
    clearTimeout(t);
    t = window.setTimeout(draw, 200);
  });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
}

const CHARTS: Record<string, (el: HTMLElement) => Promise<void>> = { swap, edits };

export async function mount(el: HTMLElement) {
  const fn = CHARTS[el.dataset.chart ?? ''];
  if (!fn) return;
  try {
    await fn(el);
  } catch (e) {
    errorBox(el, e);
  }
}
