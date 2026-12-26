// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

// Picks a drawing from pictures.svg by the words in a product's title. For another store, add a
// <symbol> there and its words here. A title without a match gets the plain box.
const WORDS = [
  ["spool", /filament|spool/],
  ["hook", /\bhooks?\b(?! (&|and) loop)|\bpeg/],
  ["bag", /pen(cil)? case|pouch|\bbags?\b/],
  ["marker", /highlighter|marker|sharpie/],
  ["eraser", /eraser/],
  ["stapler", /stapler|staples?\b/],
  ["pad", /clipboard/],
  ["clip", /\bclips?\b/],
  ["pencil", /pencil|lead refill|crayon/],
  ["calculator", /calculator/],
  ["notebook", /notebook|journal|planner|calendar/],
  ["ink", /\bink cart|toner|cartridge|drum unit/],
  ["screw", /screw|\bbolts?\b|\bnuts?\b|washer|\bnails?\b/],
  ["drill", /\bdrill|\bbits?\b|\bend mill/],
  ["thermometer", /thermometer|humidity|hygrometer/],
  ["glue", /glue|epoxy|adhesive\b(?! (tape|label))|sealant|\bcement/],
  ["pen", /\bpens?\b|ink refill|gel ink|fountain|\brefill\b|\bink\b/],
  ["binder", /binder/],
  ["folder", /folder|filing|file /],
  ["label", /label|\btabs?\b|tags?\b|sticker/],
  ["mousepad", /\bmouse ?(pads?|mats?)\b|gaming surface/],
  ["mouse", /\bmouse\b(?! ?(pad|mat))/],
  ["tape", /\btape\b/],
  ["strap", /lanyard|badge|strap/],
  ["headset", /headset|headphone|earbud/],
  ["memory", /memory (card|stick)|micro ?sd|\bsd(hc|xc)?[- ]cards?\b/],
  ["tweezers", /tweezer|forceps|hemostat/],
  ["jar", /\bjars?\b|yeast|brew(?!.*tubing)|wine|acid blend|enzyme/],
  ["flask", /flask|hydrometer|beaker|test tube|graduated|pipette|borosilicate/],
  ["bottle", /bottle|\bfluid\b|\bgallon\b|cleaner/],
  ["hose", /\bhose|tubing|\btube\b|\bpipe\b|fitting|valve/],
  ["wire", /\bwires?\b|cable|connector|terminal|heat shrink|\bplug\b/],
  ["wire", /(?<!nintendo |- |\[)\bswitch\b/],
  ["printer", /printer|scanner/],
  ["keyboard", /keyboard|keycap/],
  ["pad", /\bpads?\b|notes?\b/],
  ["envelope", /envelope|mail/],
  ["board", /board|easel/],
  ["desk", /desk|chair|shel[fv]|stand|drawer|organizer|cabinet/],
  ["paper", /paper|cards?\b|certificate|sheets?/],
  ["gamepad", /game ?pad|joy-?con\b|joystick|thumb ?(stick|grip)|racing wheel/],
  ["gamepad", /(game|xbox|ps\d|wireless|wired|pro) controller/],
  ["console", /\bconsole\b|^nintendo switch (with|lite -)/],
  ["game", /nintendo|xbox|play ?station|\bps ?(\d|one|vita|p)\b|\bwii\b|\bsega\b|\bgames?\b/],
  ["game", /\b3?ds\b|\bsteam\b|\bdigital code|\[(online game code|download)|- pc\b|game ?(boy|cube)/],
];

// Some drawings take the color that the title names.
const COLORS = {
  black: "#4a5160",
  white: "#eef0f3",
  red: "#cf5f55",
  green: "#6aa574",
  yellow: "#ecc94f",
  orange: "#e08d4a",
  purple: "#8d77b8",
  pink: "#dd90ab",
  silver: "#b4bac4",
  gray: "#9aa1ad",
  grey: "#9aa1ad",
  gold: "#cfa443",
  wood: "#b98d5c",
  clear: "#dbe6e8",
  blue: "#5f82c4",
  cyan: "#45b0c9",
  magenta: "#c4568c",
};
const COLOR = new RegExp(`\\b(${Object.keys(COLORS).join("|")})\\b`, "i");

/** The first color that a title names, as in "black", or undefined. */
export const colorOf = (title) => title.match(COLOR)?.[0].toLowerCase();

/** An <svg> element for a product. */
export function picture(title) {
  const words = title.toLowerCase();
  const find = (text) => WORDS.find(([, pattern]) => pattern.test(text))?.[0];
  // The part before the first comma says what the product is, so it goes first.
  const name = find(words.split(",")[0]) ?? find(words) ?? "box";

  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  svg.setAttribute("class", "picture");
  svg.setAttribute("aria-hidden", "true");
  svg.style.setProperty("--color", COLORS[colorOf(title)] ?? "");
  use.setAttribute("href", `pictures.svg#${name}`);
  svg.append(use);
  return svg;
}
