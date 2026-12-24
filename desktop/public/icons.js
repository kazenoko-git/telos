// One line-icon set for the whole app: 24 × 24, drawn with round 1.6 px strokes and no fill.
// Block icons show what the block does (the curve an activation draws, the reshaping a shape
// block performs). Every operator and action has its own icon; tests check that none is missing
// and that no two blocks share one.
const ring = (x, y, r = 1.4) => `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`;
const circled = inner => "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18 " + inner;
const bell = (y = 12, h = 8) => `M3 ${y}c4 0 5-${h} 9-${h}s5 ${h} 9 ${h}`;
const loopArrow = "M5 10V9a4 4 0 0 1 4-4h8 M15 3l2 2-2 2 M19 14v1a4 4 0 0 1-4 4H7 M9 21l-2-2 2-2";

const ICONS = {
  // Interface actions
  folder: "M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z M3 10h18",
  file: "M5 3h9l5 5v13H5Z M14 3v6h5 M9 13h6 M9 17h4",
  attach: "M9 13l7-7a2.2 2.2 0 0 1 3 3L9 19a4 4 0 0 1-6-6L14 2 M7 15l9-9",
  send: "M12 20V4 M5 11l7-7 7 7",
  spark: "M10 3Q11 12 19 13Q11 14 10 22Q9 14 1 13Q9 12 10 3Z M19 2v6 M16 5h6",
  settings: "M3 7h5m4 0h9M3 17h10m4 0h4 M8 5h4v4H8z M13 15h4v4h-4z",
  play: "M7 4.5v15l12-7.5z",
  stop: "M6 6h12v12H6z",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  external: "M14 4h6v6 M20 4l-9 9 M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5",
  plus: "M12 5v14M5 12h14",
  minus: "M5 12h14",
  more: "M6 12h.01M12 12h.01M18 12h.01",
  sliders: "M4 6h16M4 12h16M4 18h16 M9 4v4M15 10v4M11 16v4",
  pin: "M15 4l5 5-3 3 1 5-4-4-5 5-1-1 5-5-4-4 5 1 3-3Z",
  chevron: "M6 9l6 6 6-6",
  check: "M5 12.5l4.5 4.5L19 7.5",
  refresh: "M20 12a8 8 0 1 1-2.34-5.66L20 8.5M20 4v4.5h-4.5",
  key: "M7 14a4 4 0 1 1 3.7-2.5L21 11.5v3h-3v2.5h-3v-2.5h-4.3A4 4 0 0 1 7 14Z",
  inspector: "M3 5h18v14H3z M15 5v14",
  layers: "M12 3l9 5-9 5-9-5 9-5Z M3 13l9 5 9-5",
  x: "M6 6l12 12M18 6L6 18",
  star: "M12 3.5l2.6 5.3 5.9.9-4.3 4.1 1 5.8-5.2-2.8-5.2 2.8 1-5.8-4.3-4.1 5.9-.9z",
  undo: "M9 14L4 9l5-5 M4 9h11a5 5 0 0 1 0 10h-3",
  redo: "M15 14l5-5-5-5 M20 9H9a5 5 0 0 0 0 10h3",
  copy: "M8 8h12v12H8z M16 8V4H4v12h4",
  research: "M3 7a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3v10a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3Z M14 4v16 M17 9h1 M17 12h1",
  rename: "M4 16 16 4l4 4L8 20H4Z M14 6l4 4",
  appearance: "M20 14.5A8.5 8.5 0 1 1 9.5 4a7 7 0 0 0 10.5 10.5Z",
  search: "M10.5 4a6.5 6.5 0 1 0 0 13a6.5 6.5 0 1 0 0-13 M15.5 15.5 20 20",
  book: "M12 6.5C10 5 7 4.5 4 5.5v13c3-1 6-.5 8 1 2-1.5 5-2 8-1v-13c-3-1-6-.5-8 1Z M12 6.5v13",
  code: "M8.5 7.5 4 12l4.5 4.5 M15.5 7.5 20 12l-4.5 4.5 M13.5 5l-3 14",

  // Starters: what each one works on
  "starter-shapes": "M7.5 3.5a3.5 3.5 0 1 0 0 7a3.5 3.5 0 1 0 0-7 M14 4h6v6h-6z M7.5 13.5l4 7h-8z M14 14h6 M17 14v6",
  "starter-writer": "M4 20h4L19 9l-4-4L4 16z M13 7l4 4 M14 20h6",
  "starter-colors": "M12 3.5c3.6 4.6 6 7.9 6 11a6 6 0 0 1-12 0c0-3.1 2.4-6.4 6-11Z M9.5 15a2.5 2.5 0 0 0 2.5 2.5",

  // Kinds of data a connection carries
  globe: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18 M3 12h18 M12 3c2.5 2.5 3.8 5.5 3.8 9s-1.3 6.5-3.8 9 M12 3c-2.5 2.5-3.8 5.5-3.8 9s1.3 6.5 3.8 9",
  download: "M12 4v11 M7 10l5 5 5-5 M5 19h14",
  cloud: "M7 18h10a4 4 0 0 0 .6-7.96A6 6 0 0 0 6.1 9.1 4.5 4.5 0 0 0 7 18z",
  "kind-tokens": "M5 7h3v10H5z M10.5 7h3v10h-3z M16 7h3v10h-3z",
  "kind-vector": "M3 12h18 M6 10v4 M10 10v4 M14 10v4 M18 10v4",
  "kind-sequence": "M3 6h18 M3 12h18 M3 18h18",
  "kind-image": "M4 4h16v16H4z M4 15l5-5 4 4 2-2 5 5 M15 8h.01",
  "kind-volume": "M4 9l4-4h12v11l-4 4H4z M4 9h12v11 M16 9l4-4",

  // Workspaces (tabs and the launcher)
  "view-Playground": "M5 5h14v10H9l-4 4z M9 9h6 M9 12h4",
  "view-Serve": "M4 5h16v5H4z M4 14h16v5H4z M7 7.5h1 M7 16.5h1",
  "view-Datasets": "M4 7c0-4 16-4 16 0s-16 4-16 0z M4 7v10c0 4 16 4 16 0V7 M4 12c0 4 16 4 16 0",
  "view-Training": "M3 19h18 M5 15l4-4 4 2 6-7",
  "view-Evaluation": "M6 4h12v16H6z M9 9h6 M9 13h6 M9 16h4",
  "view-Benchmarks": "M4 19h16 M7 15V9 M12 15V5 M17 15v-4",
  "view-Verification": "M12 3l7 3v6c0 4-4 7-7 9-3-2-7-5-7-9V6z M9 12l2 2 4-4",
  "view-Blueprints": "M3 4h6v5H3z M15 4h6v5h-6z M9 15h6v5H9z M6 9v3h12V9 M12 12v3",
  "view-Accounts": "M15 8a3 3 0 1 1-6 0 3 3 0 0 1 6 0z M5 20v-2a7 7 0 0 1 14 0v2",
  "view-Endpoints": "M4 6h6v6H4z M14 12h6v6h-6z M10 9h3l3 3",
  "view-Runs": "M12 7v5l3 2 M21 12a9 9 0 1 1-9-9 9 9 0 0 1 9 9z",
  "view-New": "M12 5v14M5 12h14",
  "view-Library": "M4 4h4v16H4z M10 4h4v16h-4z M16 5l4 1-3 14-4-1z",

  // Layers
  "op-linear": [ring(5, 6), ring(5, 12), ring(5, 18), ring(19, 9), ring(19, 15),
    "M6.4 6l11.2 3 M6.4 6l11.2 9 M6.4 12l11.2-3 M6.4 12l11.2 3 M6.4 18l11.2-9 M6.4 18l11.2-3"].join(" "),
  "op-conv1d": "M3 10h18v5H3z M7.5 10v5 M12 10v5 M16.5 10v5 M6 7.5h7.5v10H6z",
  "op-conv2d": "M4 6h14v14H4z M4 10.7h14 M4 15.3h14 M8.7 6v14 M13.3 6v14 M2 4h9v9H2z",
  "op-conv3d": "M4 9l4-4h12v11l-4 4H4z M4 9h12v11 M16 9l4-4 M4 14.5h12 M10 9v11",
  "op-conv_transpose2d": "M3 10h11v11H3z M3 15.5h11 M8.5 10v11 M14 10l7-7 M15.5 3H21v5.5",
  "op-up3d": "M3 12l3-3h8v8l-3 3H3z M3 12h8v8 M11 12l3-3 M14 9l7-6 M15.5 3H21v5.5",
  "op-upsample": "M4 13h7v7H4z M11 13l9-9 M14.5 4H20v5.5",
  "op-max_pool2d": "M2 6h11v11H2z M2 11.5h11 M7.5 6v11 M15 7.5h7v8h-7z M16.8 13 18.5 10.2l1.7 2.8",
  "op-avg_pool2d": "M2 6h11v11H2z M2 11.5h11 M7.5 6v11 M15 7.5h7v8h-7z M16.6 11.5h3.8",
  "op-pool3d": "M2 9l3-3h7v8l-3 3H2z M2 9h7v8 M9 9l3-3 M15 7.5h7v8h-7z M16.8 13 18.5 10.2l1.7 2.8",
  "op-embedding": "M3 5h11v14H3z M3 9.7h11 M3 14.3h11 M14 12h7 M18.5 9.5l2.5 2.5-2.5 2.5",
  "op-positional_embedding": "M3 7h5v5H3z M9.5 7h5v5h-5z M16 7h5v5h-5z M5.5 16v3 M11 16v3 M13 16v3 M16.5 16v3 M18.5 16v3 M20.5 16v3",
  "op-dropout": [ring(6, 6), ring(12, 6), ring(18, 6), ring(6, 12), ring(18, 12), ring(6, 18), ring(18, 18),
    "M10.5 10.5l3 3 M13.5 10.5l-3 3 M10.5 16.5l3 3 M13.5 16.5l-3 3"].join(" "),
  "op-identity": "M4 9h16 M4 15h16",
  "op-reparameterize": bell(14, 8) + " M12 14v3.5 " + ring(12, 19.5, 1.6),

  // Math
  "op-add": circled("M12 7.5v9 M7.5 12h9"),
  "op-sub": circled("M7.5 12h9"),
  "op-mul": circled("M8.8 8.8l6.4 6.4 M15.2 8.8l-6.4 6.4"),
  "op-div": circled("M7.5 12h9 " + ring(12, 8.5, .9) + " " + ring(12, 15.5, .9)),
  "op-matmul": "M3 9h9v5H3z M15 3h5v11h-5z M7.5 17v3 M17.5 17v3 M6 20h13",
  "op-amax": "M5 21v-6 M12 21v-11 M19 21v-8 M9 6l3-3 3 3",
  "op-mean": "M7 10l10 10 M17 10 7 20 M6 5h12",
  "op-sum": "M18 5H6l6.5 7L6 19h12",
  "op-vector_norm": "M4 4v16 M7 4v16 M17 4v16 M20 4v16 M10 9l4 6 M14 9l-4 6",
  "op-detach": "M21 12H10 M14 8l-4 4 4 4 M5 4v16",
  "op-scale_shift": "M4 3v17h17 M4 15l16-10",
  "op-clamp": "M3 7h18 M3 17h18 M3 14l3-7h4l3 10h4l4-7",
  "op-constant": "M4 3v17h17 M4 11h16",
  "op-randn_like": "M4 4h16v16H4z " + [ring(8.5, 8.5), ring(12, 12), ring(15.5, 15.5)].join(" "),
  "op-sinusoidal_embedding": "M3 12c1.5-6 4.5-6 6 0s4.5 6 6 0 4.5-6 6 0",

  // Normalization: a bell curve over what it normalizes across
  "op-layer_norm": bell(12, 8) + " M3 15h18v5H3z M9 15v5 M15 15v5",
  "op-rms_norm": bell(12, 8) + " M3 17h3l2 3 3-6h10",
  "op-group_norm": bell(12, 8) + " M3 15h8v5H3z M13 15h8v5h-8z",
  "op-batch_norm2d": bell(11, 7) + " M7 15h14v6H7z M4 18v-6h3",

  // Activations: the curve each one draws
  "op-relu": "M3 16h9l9-10",
  "op-gelu": "M3 15c4 0 5.5 2 7.5 2S14 12 21 5",
  "op-silu": "M3 14c3 0 5 4.5 7 4.5S15 13 21 5",
  "op-softplus": "M3 16c5 0 8-.5 10-2.5S18 8 21 6",
  "op-tanh": "M3 12h18 M3 19h3c4 0 4-14 8-14h7",
  "op-sigmoid": "M3 20h18 M3 17h3c4 0 4-11 8-11h7",
  "op-softmax": "M3 20h18 M6 20v-3 M10 20v-12 M14 20v-6 M18 20v-2",

  // Shape: the rearrangement each one performs
  "op-flatten": "M3 3h8v8H3z M3 7h8 M7 3v8 M7 13v2.5 M5.5 14l1.5 1.5L8.5 14 M3 18h18v3H3z",
  "op-reshape": "M3 4h6v16H3z M12 14h9v6h-9z M12 6l5 5 M17 7v4h-4",
  "op-broadcast_spatial": "M3 10h3v4H3z M10 4h11v16H10z M10 9.3h11 M10 14.6h11 M7 12h2",
  "op-unsqueeze": "M9 7h6v10H9z M7 12H2.5 M4.5 10l-2 2 2 2 M17 12h4.5 M19.5 10l2 2-2 2",
  "op-squeeze": "M9 7h6v10H9z M2.5 12H7 M5 10l2 2-2 2 M21.5 12H17 M19 10l-2 2 2 2",
  "op-permute": "M4 7h3l10 10h3 M4 17h3L17 7h3 M18 5l2 2-2 2 M18 15l2 2-2 2",
  "op-slice": "M3 6h18v12H3z M14 3v18 M14 6h7v12h-7",
  "op-index_select": "M10 5h11 M10 12h11 M10 19h11 M3 12h4 M5 10l2 2-2 2",
  "op-gather": "M3 4l6 6 M3 20l6-6 M3 12h6 M11 8h8v8h-8z",
  "op-scatter_add": "M3 8h8v8H3z M13 10l7-6 M13 14l7 6 M13 12h8 M17 2.5v4 M15 4.5h4",
  "op-chunk": "M3 6h5v12H3z M10 6h4v12h-4z M16 6h5v12h-5z",
  "op-concat": "M3 6h18v12H3z M12 6v12 M8 10v4 M6 12h4",
  "op-topk": "M5 21v-11 M10 21v-15 M15 21v-6 M20 21v-4 M3.5 3.5h8 M3.5 3.5v2 M11.5 3.5v2",

  // Sequences
  "op-fixed_graph": [ring(12, 5, 1.8), ring(5, 18, 1.8), ring(19, 18, 1.8),
    "M11 6.6 6 16.4 M13 6.6l5 9.8 M6.8 18h10.4"].join(" "),
  "op-causal_mask": "M4 4h16v16H4z M4 4l16 16 M4 9l11 11 M4 14l6 6",
  "op-rnn": "M2 9h5v6H2z M9.5 9h5v6h-5z M17 9h5v6h-5z M7 12h2.5 M14.5 12H17",
  "op-gru": "M2 9h5v6H2z M9.5 9h5v6h-5z M17 9h5v6h-5z M7 12h2.5 M14.5 12H17 M4.5 15v4h15v-4",
  "op-lstm": "M2 9h5v6H2z M9.5 9h5v6h-5z M17 9h5v6h-5z M7 12h2.5 M14.5 12H17 M4.5 9V5h15v4",
  "op-ssm_step": "M3 9h6v6H3z M15 9h6v6h-6z M9 12h6 M13 10l2 2-2 2 M18 9V6a3 3 0 0 0-3-3H9a3 3 0 0 0-3 3v3",

  // Attention, routing and graphs
  "op-attention": [ring(5, 17), ring(12, 17), ring(19, 17),
    "M5.5 15.6C7 10 10.5 10 11.5 15.6 M12.5 15.6c1-5.6 4.5-5.6 6 0 M5 15.6C7 5 17 5 19 15.6"].join(" "),
  "op-cross_attention": [ring(5, 5), ring(12, 5), ring(19, 5), ring(5, 19), ring(12, 19), ring(19, 19),
    "M5.7 17.7 11.3 6.3 M12 17.6V6.4 M12.7 17.7l5.6-11.4 M18.3 17.7 5.7 6.3"].join(" "),
  "op-moe_dispatch": ring(4.5, 12, 1.8) + " M6.2 11 15 5 M6.3 12H15 M6.2 13l8.8 6 M15 3h6v4h-6z M15 10h6v4h-6z M15 17h6v4h-6z",
  "op-graph_aggregate": ring(12, 12, 2.2) + " " + [ring(4, 4, 1.6), ring(20, 4, 1.6), ring(4, 20, 1.6), ring(20, 20, 1.6)].join(" ") +
    " M5.2 5.2l4.6 4.6 M18.8 5.2l-4.6 4.6 M5.2 18.8l4.6-4.6 M18.8 18.8l-4.6-4.6",

  // Diffusion
  "op-cosine_schedule": "M3 3v17h18 M5 5c6 0 9 7 15 13",
  "op-ddpm_add_noise": "M3 6h13v13H3z " + [ring(7, 10, 1), ring(12, 9, 1), ring(9, 15, 1), ring(13, 15, 1)].join(" ") + " M19.5 2.5v6 M16.5 5.5h6",
  "op-ddpm_reverse_step": "M3 6h13v13H3z M6 16c2-6 4-6 7-7 " + ring(12, 15, 1) + " M16.5 5.5h6",

  // Losses: the error each one measures
  "op-mse_loss": "M3 4c2.5 15 15.5 15 18 0 M3 20h18",
  "op-l1_loss": "M3 4l9 14 9-14 M3 20h18",
  "op-cross_entropy": "M4 3c0 9 4 15 17 16 M4 3v17h17",
  "op-bce_with_logits": "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18 M12 3v18 M12 8l5-3.5 M12 13l7-4 M12 18l6-3",
  "op-kl_divergence": "M2 19c3 0 4-9 7-9s4 9 7 9 M8 19c3 0 4-12 7-12s4 12 7 12",
  "op-clip_contrastive_loss": [ring(4.5, 6), ring(4.5, 12), ring(4.5, 18), ring(19.5, 6), ring(19.5, 12), ring(19.5, 18),
    "M6 6h12 M6 12h12 M6 18h12 M6 7l12 10"].join(" "),

  // Control: shaped like the flow they create
  "op-branch": "M12 21v-8 M12 13 5.5 5 M12 13l6.5-8 M5 9.5V5h4.5 M14.5 5H19v4.5",
  "op-loop": loopArrow,
  "op-until": loopArrow + " M12 9v6",
  "op-scan": "M3 12h16 M6 9v6 M10 9v6 M14 9v6 M18 9l3 3-3 3",
  "op-compare": "M7 5l10 7-10 7",
  "op-cond": "M3 6h5l8 12h5 M3 18h5l2.5-3.5 M16 6h5 M13.5 9.5 16 6",
  "op-subgraph": "M3 4h18v16H3z M7 9h4v6H7z M13 9h4v6h-4z M11 12h2",
  "op-function": "M16 4c-3 0-4 1.5-4.6 5l-1.4 7c-.6 3.4-1.6 4-4 4 M8 10h8",
  "op-custom": "M8 7l-5 5 5 5 M16 7l5 5-5 5 M14 4l-4 16",
};

function uiIcon(name, className = "workspace-icon") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", className);
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(svg.namespaceURI, "path");
  // A missing icon shows nothing rather than a misleading arrow; the icon tests catch it first.
  if (!ICONS[name]) console.warn("Missing icon:", name);
  path.setAttribute("d", ICONS[name] || "");
  svg.append(path);
  return svg;
}

// Puts an icon on a button: before the words for an action, after them for a link to another tab.
function withIcon(target, name, after = false) {
  target[after ? "append" : "prepend"](uiIcon(name, "workspace-icon inline-icon"));
  return target;
}

// An icon-only button; its label is read out and shown on hover.
function iconOnly(target, name, label) {
  target.replaceChildren(uiIcon(name));
  target.setAttribute("aria-label", label);
  if (!target.title) target.title = label;
  return target;
}

// Buttons written in the page name their icon with data-icon.
document.addEventListener("DOMContentLoaded", () => {
  for (const target of document.querySelectorAll("[data-icon]")) target.prepend(uiIcon(target.dataset.icon));
});

const opIcon = key => uiIcon(ICONS["op-" + key] ? "op-" + key : "op-custom", "block-icon");
const viewIcon = view => uiIcon("view-" + view);
