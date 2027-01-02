// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

// The demo page: a shelf of purchases, and the recommendations for it. All it knows about the
// model is the store description, `Demo.describe()` in server.py.

import { colorOf, picture } from "./pictures.js";

const LENGTH = 10; // recommendations on screen
const PICKS = 8; // products offered at a time
const NAME = 52; // letters in a product's short name

let store; // the store description. A recording also holds `recorded` and `answers`.
let shelf = []; // the purchases, oldest first: {item, out}. An item is a position in store.items.
let shopper = null; // the example that the shelf started from
let outOfStock = []; // items that the visitor hides. The model is not told.
let answer = {}; // the latest answer: {question, candidates, ...} or {question, error}
let previous = null; // the rows on screen before the last change
let revealed = false; // whether to show what the shopper bought next
let asking = false;

const $ = (id) => document.getElementById(id);
const title = (item) => store.items[item].title;
const code = (item) => store.items[item].code; // products can share a code
const mode = () => ($("table").checked ? "table" : "none");

/** The items that the model is told about. */
const purchases = (from = shelf) =>
  from
    .filter((p) => !p.out)
    .map((p) => p.item)
    .slice(-store.max_history);

const question = () => [mode(), ...purchases()].join(" ");
const isAnswered = () => answer.question === question();

/** A recording cannot answer everything. An empty shelf needs no answer. */
const canAnswer = (items) => !store.recorded || !items.length || items.join(" ") in store.answers;

// ---------------------------------------------------------------- Questions and answers

async function ask(items, mode) {
  if (store.recorded) {
    const saved = store.answers[items.join(" ")];
    return { request: saved.request, ...saved[mode] };
  }
  const start = performance.now();
  const response = await fetch("api/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ history: items, mode }),
    signal: AbortSignal.timeout(120_000),
  });
  const reply = await response.json();
  if (!response.ok) throw new Error(reply.error);
  return { ...reply, page_ms: Math.round(performance.now() - start) };
}

function explainError(error) {
  if (error.name === "TimeoutError") return "No answer after two minutes.";
  if (error instanceof TypeError) return "The demo server is not running.";
  return error.message;
}

/**
 * Ask until the answer belongs to what is on the shelf. There is one question at a time: a change
 * made meanwhile is asked next, and the answer that it made out of date is dropped.
 */
async function refresh() {
  if (asking) return;
  asking = true;
  while (purchases().length && !isAnswered()) {
    const asked = question();
    const result = await ask(purchases(), mode()).catch((e) => ({ error: explainError(e) }));
    if (asked === question()) {
      answer = { question: asked, ...result };
      draw();
    }
  }
  asking = false;
}

function change(newShelf, from = shopper) {
  if (answer.candidates) previous = rows();
  shelf = newShelf;
  shopper = newShelf.length ? from : null;
  if (!shopper) revealed = false; // there is no next purchase to show
  draw();
  refresh();
}

const withAdded = (item) => [...shelf, { item, out: false }];
const withFlipped = (i) => shelf.with(i, { ...shelf[i], out: !shelf[i].out });
const withSwapped = (i, j) => shelf.with(i, shelf[j]).with(j, shelf[i]);

function setOutOfStock(items) {
  outOfStock = items;
  previous = null;
  draw();
}

/** All answers that the store's rules let through, before cutting to `LENGTH`. */
function visibleRows(candidates = answer.candidates, stock = outOfStock) {
  const bought = new Set(shelf.map((p) => code(p.item)));
  const gone = new Set(stock.map(code));
  const showSeen = $("showSeen").checked;
  return candidates
    .map((c) =>
      typeof c === "number"
        ? { id: `item ${c}`, item: c, seen: bought.has(code(c)), gone: gone.has(code(c)) }
        : { id: `text ${c}`, text: c },
    )
    .filter((row) => !row.gone && (!row.seen || showSeen));
}

/** The recommendations on screen: the best answers that the store's rules let through. */
const rows = (stock = outOfStock) => visibleRows(answer.candidates, stock).slice(0, LENGTH);

// ---------------------------------------------------------------- Product names

/** A title in its parts, which commas, dashes, brackets and a later "for" or "with" separate. */
const parts = (text) =>
  text
    .replace(/\s?\((r|tm)\)/gi, "")
    .split(/,\s|\s[-|\u2013]\s|\s?\(|\)|\s\[|\]$|;\s|(?<=.{10})\s(?:for|with)\s/i)
    .map((part) => part.trim())
    .filter(Boolean);

/**
 * "HP CN050AN#140 951 Ink Cartridge, Cyan (CN050AN) for Officejet Pro 251, 276, 8100..." becomes
 * "HP CN050AN#140 951 Ink Cartridge, cyan".
 */
function shortName(text) {
  let [name = text, second] = parts(text);
  if (name.length < 10 && second) name += `, ${second}`;
  if (name.length > NAME) name = `${name.slice(0, NAME).replace(/\s+\S*$/, "")}\u2026`;
  const color = colorOf(text);
  return color && !colorOf(name) ? `${name}, ${color}` : name;
}

/**
 * Short names for items that are shown together. Those that would get the same name also get the
 * first part of their title that differs.
 */
function namesFor(items) {
  const titles = [...new Set(items.map(title))];
  return (item) => {
    const name = shortName(title(item));
    const alike = titles.filter((other) => shortName(other) === name);
    const own = parts(title(item)).find((part) => !alike.every((t) => parts(t).includes(part)));
    return own && own !== name ? `${name}, ${own}` : name;
  };
}

// ---------------------------------------------------------------- Drawing

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

/** `label` says what the button does, for the tooltip and for screen readers. */
function button(label, onclick, ...children) {
  const node = element("button", { title: label, onclick }, ...children);
  node.ariaLabel = label;
  node.dataset.id = label;
  return node;
}

/** A button that puts `newShelf` on the shelf, switched off if a recording has no answer for it. */
function shelfButton(label, newShelf, ...children) {
  const node = button(label, () => change(newShelf), ...children);
  if (!canAnswer(purchases(newShelf))) {
    node.disabled = true;
    node.title = "No saved answer for this step";
  }
  return node;
}

function draw() {
  const focused = document.activeElement?.dataset.id;
  drawShelf();
  drawPicks();
  drawList();
  drawNext();
  drawStock();
  drawDetails();
  // Everything above was made anew, so give the focus back to the same button.
  if (focused) document.querySelector(`[data-id="${CSS.escape(focused)}"]`)?.focus();
}

function drawShelf() {
  const editing = $("edit").ariaPressed === "true";
  const name = namesFor(shelf.map((p) => p.item));
  const kept = shelf.filter((p) => !p.out);
  const sent = new Set(kept.slice(-store.max_history));

  const products = shelf.map((purchase, i) => {
    const full = title(purchase.item);
    const product = shelfButton(
      `${purchase.out ? "Put back" : "Leave out"}: ${full}`,
      withFlipped(i),
      picture(full),
      element("span", { className: "name" }, name(purchase.item)),
    );
    const node = element("li", {}, product);
    if (purchase.out) node.className = "out";
    else if (!sent.has(purchase)) node.className = "unsent";
    if (editing) {
      const earlier = shelfButton(
        `Move earlier: ${full}`,
        i ? withSwapped(i, i - 1) : shelf,
        "\u2190",
      );
      const remove = shelfButton(`Remove: ${full}`, shelf.toSpliced(i, 1), "\u00d7");
      const last = i === shelf.length - 1;
      const later = shelfButton(
        `Move later: ${full}`,
        last ? shelf : withSwapped(i, i + 1),
        "\u2192",
      );
      earlier.disabled ||= i === 0;
      later.disabled ||= last;
      node.append(element("div", { className: "move" }, earlier, remove, later));
    }
    return node;
  });

  const open = !$("adder").hidden;
  const add = button(
    open ? "Close the search" : "Add a product",
    toggleAdder,
    open ? "\u00d7" : "+",
  );
  add.id = "add";
  const scroll = $("history").scrollLeft;
  $("history").replaceChildren(...products, element("li", {}, add));
  $("history").scrollLeft = scroll;

  $("clear").hidden = !editing || !shelf.length;
  $("another").hidden = !store.examples.length;
  const grey = products.some((node) => node.firstChild.disabled);
  if (!shelf.length) $("hint").textContent = "Nothing yet. Add a product with +.";
  else if (kept.length > store.max_history)
    $("hint").textContent = `Only the last ${store.max_history} are sent to the model.`;
  else if (kept.length < shelf.length)
    $("hint").textContent =
      `Tap it again to put it back.${grey ? " Grey ones have no saved answer." : ""}`;
  else
    $("hint").textContent =
      `${shopper ? store.examples_note : ""} Tap a product to see the list without it.`.trim();
}

function toggleAdder() {
  $("adder").hidden = !$("adder").hidden;
  $("search").value = "";
  draw();
  if (!$("adder").hidden && !store.recorded) $("search").focus();
}

function drawPicks() {
  if ($("adder").hidden) return;
  const words = $("search").value.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = (product) => words.every((word) => product.title.toLowerCase().includes(word));
  const found = words.length
    ? store.items.flatMap((product, i) => (matches(product) ? [i] : []))
    : store.shelf;

  let offered = found.slice(0, PICKS);
  const saved = offered.filter((item) => canAnswer(purchases(withAdded(item))));
  const note = $("found");
  if (!offered.length) note.textContent = "Nothing found.";
  else if (saved.length === offered.length) note.textContent = "";
  else if (saved.length || !shelf.length)
    note.textContent = "Grey products have no saved answer for this shelf.";
  else {
    offered = [];
    const label = "Start with an empty shelf";
    const empty = button(label, () => change([]), label);
    empty.className = "pill";
    note.replaceChildren(
      "This recording has no answer for this shelf with one more product.",
      empty,
    );
  }
  const name = namesFor(offered);
  $("picks").replaceChildren(
    ...offered.map((item) => {
      const label = element("span", { className: "name" }, name(item));
      const pick = shelfButton(`Add: ${title(item)}`, withAdded(item), picture(title(item)), label);
      return element("li", {}, pick);
    }),
  );
}

function drawList() {
  const list = $("list");
  const current = isAnswered() && purchases().length > 0;
  const shown = answer.candidates && purchases().length ? rows() : [];
  list.dataset.shown = current ? answer.question : "";
  list.classList.toggle("wait", !current);
  $("message").replaceChildren(...message(current, shown));
  if (!current && shown.length) return; // keep the old list, dimmed, until the answer is there

  const tops = new Map([...list.children].map((li) => [li.dataset.key, li.offsetTop]));
  const items = shown.filter((row) => row.item !== undefined).map((row) => row.item);
  const name = namesFor([...shelf.map((p) => p.item), ...items]);
  list.replaceChildren(...shown.map((row, i) => drawRow(row, i, name)));
  slide(list, tops);
}

/** What the line above the list says, if anything. */
function message(current, shown) {
  if (!purchases().length) return ["Put a product on the shelf to see a list."];
  if (!current) return [];
  if (answer.error) {
    const again = () => {
      answer = {};
      draw();
      refresh();
    };
    return [`${answer.error} `, button("Try again", again, "Try again")];
  }
  const wrong = shown.filter((row) => row.text !== undefined).length;
  if (wrong) {
    let count = `${wrong} of these ${shown.length} are not products`;
    if (wrong === shown.length) count = "none of these are products";
    else if (wrong === 1) count = `1 of these ${shown.length} is not a product`;
    return [`Without that rule, ${count}. ${store.rule_note ?? ""}`.trim()];
  }
  const hidden = answer.candidates.length - shown.length;
  if (shown.length < LENGTH)
    return [
      `Only ${shown.length} left. The model's other ${hidden} answers are already bought or out ` +
        "of stock.",
    ];
  if (shown.some((row, i) => !isNext(row) && !row.seen && mark(row, i)))
    return ["Marked: what is new in the list, or moved up or down, since your last change."];
  return [];
}

const isNext = (row) => revealed && row.item !== undefined && code(row.item) === code(shopper.next);

/** What the shopper really bought next, and whether the model had it in the list. */
function drawNext() {
  $("next").hidden = !shopper;
  $("next").ariaExpanded = String(revealed);
  $("bought-next").hidden = !revealed || !isAnswered() || !answer.candidates;
  if ($("bought-next").hidden) return;

  const { next } = shopper;
  const i = rows().findIndex(isNext);
  const hiddenByStock =
    i < 0 && rows(outOfStock.filter((item) => code(item) !== code(next))).some(isNext);
  const hiddenByShelf =
    i < 0 && !$("showSeen").checked && shelf.some((p) => code(p.item) === code(next));
  let verdict = `The model got it right: this is number ${i + 1} above.`;
  if (hiddenByStock)
    verdict = "The model got it right, but it is marked out of stock, so the list above hides it.";
  else if (hiddenByShelf)
    verdict = "It is on the shelf already, so the list above leaves it out.";
  else if (i < 0) verdict = "The model missed it: this is not in the list above.";
  const missed = i < 0 && !hiddenByStock && !hiddenByShelf;
  $("bought-next").replaceChildren(
    picture(title(next)),
    element(
      "div",
      {},
      element("p", {}, "They bought this next:"),
      element("strong", {}, shortName(title(next))),
      element("p", {}, verdict),
      element("p", { className: "soft" }, missed ? store.note : ""),
    ),
  );
}

/** Move the rows from where they were, and let new ones come in from the left. */
function slide(list, tops) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  for (const li of list.children) {
    const top = tops.get(li.dataset.key);
    if (top === li.offsetTop) continue;
    const from =
      top === undefined
        ? { opacity: 0, transform: "translateX(-24px)" }
        : { transform: `translateY(${top - li.offsetTop}px)` };
    const to = { opacity: 1, transform: "none" };
    li.animate([from, to], { duration: 550, easing: "cubic-bezier(.3, .8, .3, 1)" });
  }
}

function mark(row, i) {
  if (isNext(row)) return "bought next";
  if (row.seen) return "already bought";
  if (row.text !== undefined) return "not in the store";
  if (!previous) return "";
  const before = previous.findIndex((old) => old.id === row.id);
  if (before < 0) return "new";
  if (before > i) return `\u2191 ${before - i}`;
  return before < i ? `\u2193 ${i - before}` : "";
}

function drawRow(row, i, name) {
  const isProduct = row.item !== undefined;
  const full = isProduct ? title(row.item) : row.text;
  const line = element(
    "button",
    { className: "place", title: full, ariaExpanded: "false" },
    element("span", { className: "rank" }, i + 1),
    element("span", { className: "tile" }, ...(isProduct ? [picture(full)] : [])),
    element("span", {}, isProduct ? name(row.item) : `\u201c${full.trim()}\u201d`),
    element("span", { className: "mark" }, mark(row, i)),
  );
  line.dataset.id = row.id;
  const more = element("div");
  const li = element("li", {}, line, element("div", { className: "more" }, more));
  li.dataset.key = row.id;
  if (row.seen) li.className = "seen";
  else if (!isProduct) li.className = "wrong";
  li.classList.toggle("next", isNext(row));
  line.onclick = () => {
    const open = li.classList.toggle("open");
    line.ariaExpanded = String(open);
    if (open && !more.childElementCount) explain(row, more);
  };
  return li;
}

/** Fill an opened row: what can be done with the product, and where it would be otherwise. */
async function explain({ item, seen }, box) {
  const say = (text) => box.append(element("p", { className: "soft" }, text));
  if (item === undefined)
    return say(
      "The model wrote a code that no product has, so there is nothing that a store could show.",
    );

  const full = title(item);
  if (full !== shortName(full)) say(full);
  const twins = store.items.filter((other) => other.code === code(item) && other.title !== full);
  if (twins.length)
    say(`The model cannot tell it apart from: ${twins.map((t) => t.title).join("; ")}`);

  const reasons = element("div");
  box.append(reasons);
  if (!seen) {
    const add = shelfButton(`Add to the shelf: ${full}`, withAdded(item), "Add to the shelf");
    const hide = () => setOutOfStock([...outOfStock, item]);
    const none = button(`Mark as out of stock: ${full}`, hide, "Out of stock");
    add.className = none.className = "pill";
    add.hidden = add.disabled; // most recordings have no answer for it
    box.append(element("div", { className: "row" }, add, none));
  }
  await compare(item, reasons);
}

/** Ask again without each purchase in turn: where would this product be then? */
async function compare(item, box) {
  const asked = question();
  const sent = shelf
    .map((p, i) => (p.out ? -1 : i))
    .filter((i) => i >= 0)
    .slice(-store.max_history);
  const items = sent.map((i) => shelf[i].item);
  const name = namesFor(shelf.map((p) => p.item));
  const place = (candidates) =>
    visibleRows(candidates).findIndex((row) => row.item === item) + 1;
  const now = place(answer.candidates);

  for (const purchase of new Set(items)) {
    const index = sent.find((i) => shelf[i].item === purchase);
    const rest = purchases(withFlipped(index));
    if (!rest.length || !canAnswer(rest)) continue;
    const one = rest.includes(purchase) ? "one " : "";
    const result = element("strong", {}, "\u2026");
    const sentence = element("span", {}, `Without ${one}${name(purchase)}, it would `, result);
    box.append(element("p", { className: "why" }, picture(title(purchase)), sentence));
    try {
      const then = place((await ask(rest, mode())).candidates);
      if (!then) result.textContent = "not be recommended";
      else result.textContent = then === now ? `still be number ${now}` : `be number ${then}`;
    } catch {
      result.textContent = "\u2026 (no answer)";
    }
    if (asked !== question()) return;
  }
}

function drawStock() {
  $("stock").hidden = !outOfStock.length;
  $("stock").replaceChildren(
    element("span", { className: "soft" }, "Out of stock, tap to bring back:"),
    ...outOfStock.map((item) => {
      const back = () => setOutOfStock(outOfStock.filter((other) => other !== item));
      const node = button(
        `Back in stock: ${title(item)}`,
        back,
        `${shortName(title(item))} \u00d7`,
      );
      node.className = "pill";
      return node;
    }),
  );
}

// ---------------------------------------------------------------- The exact request and answer

function details() {
  const { question, candidates, ...rest } = answer;
  return {
    only_products: $("table").checked,
    bought: purchases().map((item) => store.items[item]),
    recorded: store.recorded,
    ...rest,
    recommendations: candidates.map((c) => (typeof c === "number" ? store.items[c] : { text: c })),
  };
}

/** JSON with each list of numbers on one line. */
const pretty = (value) =>
  JSON.stringify(value, null, 1).replace(/\[[-\d.,e\s]+\]/g, (list) => list.replace(/\s+/g, " "));

function drawDetails() {
  const ready = isAnswered() && Boolean(answer.candidates);
  $("download").disabled = !ready;
  $("raw").textContent = ready ? pretty(details()) : "";
  $("time").textContent = "";
  if (!ready) return;
  $("time").textContent = store.recorded
    ? `The model server took ${answer.ms} ms on ${store.recorded.gpu} when this was recorded.`
    : `The model server took ${answer.ms} ms. This page had the answer after ${answer.page_ms} ms.`;
}

function download() {
  const file = new Blob([$("raw").textContent], { type: "application/json" });
  const url = URL.createObjectURL(file);
  element("a", { href: url, download: "recommendation.json" }).click();
  URL.revokeObjectURL(url);
}

// ---------------------------------------------------------------- Start

function open(newStore) {
  store = newStore;
  outOfStock = [];
  $("table").checked = true;
  $("adder").hidden = true;
  $("search").hidden = Boolean(store.recorded);
  $("search").placeholder = `Search ${store.items.length.toLocaleString("en")} products`;
  $("credit").textContent = store.credit;
  for (const node of document.querySelectorAll(".rule"))
    node.hidden = !store.modes.includes("none");
  if (store.recorded) {
    const { date, gpu } = store.recorded;
    $("badge").textContent =
      `Real answers from the ${store.name} model, saved on ${date}. No model runs on this page.`;
    $("about-source").textContent = "Saved answers";
    $("about-answers").textContent =
      `The answers are real, from ${store.name} on vLLM-GR with ${gpu}. No model and no GPU runs ` +
      "behind this page now, so it offers only the steps that were saved. With a GPU of your " +
      "own, the same page answers every change live.";
  } else {
    $("badge").textContent = `Live answers from the ${store.name} model.`;
    $("about-source").textContent = "Live answers";
    $("about-answers").textContent = `Every change asks ${store.name}, running on vLLM-GR.`;
  }
  showShopper(store.examples[0]);
}

function showShopper(example) {
  answer = {};
  previous = null;
  revealed = false;
  $("list").replaceChildren();
  change(
    (example?.history ?? []).map((item) => ({ item, out: false })),
    example,
  );
}

async function start() {
  const live = await fetch("api/store").catch(() => null);
  if (live?.ok) {
    open(await live.json());
    $("stores").replaceChildren(element("strong", {}, store.store));
    return;
  }
  const index = await (await fetch("recorded/index.json")).json();
  const tabs = index
    .filter((entry) => entry.file)
    .map((entry) => {
      const tab = element("button", { className: "pill" }, entry.name);
      tab.onclick = async () => {
        open(await (await fetch(`recorded/${entry.file}`)).json());
        for (const other of tabs) other.ariaPressed = String(other === tab);
      };
      return tab;
    });
  $("stores").replaceChildren(...tabs);
  $("links").replaceChildren(
    ...index
      .filter((entry) => entry.url)
      .map((entry) => element("a", { href: entry.url }, entry.name)),
  );
  await tabs[0].onclick();
}

$("search").oninput = drawPicks;
$("clear").onclick = () => change([]);
$("download").onclick = download;
$("showSeen").onchange = () => {
  previous = null;
  draw();
};
$("table").onchange = () => {
  previous = null;
  draw();
  refresh();
};
$("another").onclick = () => {
  const i = store.examples.indexOf(shopper);
  showShopper(store.examples[(i + 1) % store.examples.length]);
};
$("edit").onclick = () => {
  const editing = $("edit").ariaPressed !== "true";
  $("edit").ariaPressed = String(editing);
  $("edit").textContent = editing ? "Done" : "Edit the shelf";
  drawShelf();
};
$("next").onclick = () => {
  revealed = !revealed;
  draw();
};

start().catch((error) => {
  $("badge").textContent = `No demo server and no recording found: ${error.message}`;
});
