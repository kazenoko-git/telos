// Fine-tuning examples from a Hugging Face dataset: find one, see how its columns become
// examples for the chosen method, change the match if it is wrong, and save the rows to the
// workspace so the run can be repeated without the Hub.

const EXAMPLE_PARTS = { prompt: "The prompt", response: "The answer to learn", answer: "The right answer",
  chosen: "The better answer", rejected: "The worse answer" };
const METHOD_PARTS = { sft: ["prompt", "response"], distill: ["prompt", "response"], grpo: ["prompt", "answer"], dpo: ["prompt", "chosen", "rejected"] };
// Matches that are not a single column, in words.
const MATCH_WORDS = { "instruction + input": "instruction, then its input", "shared opening": "the opening both answers share",
  conversation: "the conversation" };

function hubExamplesPanel({ method, onSaved, onClose }) {
  const panel = element("div", "", "examples-hub");
  let current = null, asked = 0;
  const say = (text, state = "") => { const note = element("p", text, "flow-summary"); note.dataset.state = state; return note; };

  function close() { panel.remove(); onClose(); }

  // Searching: suggestions for this method first, then the Hub.
  function showSearch(query = "") {
    const box = element("input");
    box.type = "search";
    box.value = query;
    box.placeholder = "Search Hugging Face datasets, like alpaca, gsm8k or ultrafeedback";
    box.setAttribute("aria-label", "Search Hugging Face datasets");
    box.spellcheck = false;
    box.autocomplete = "off";
    const heading = element("p", "", "picker-heading");
    const list = element("div", "", "examples-hub-list");
    const cancel = button("Cancel", close);
    const actions = element("div", "", "example-actions");
    actions.append(cancel);
    panel.replaceChildren(box, heading, list, actions);
    const pickRow = (id, words) => {
      const pick = button("", () => void showMatch(id), "picker-item");
      pick.type = "button";
      const icon = element("span", "", "picker-icon");
      icon.append(uiIcon("cloud"));
      const text = element("span", "", "picker-text");
      text.append(element("strong", id), element("span", words, "picker-meta"));
      pick.append(icon, text);
      return pick;
    };
    async function run(value) {
      const ask = ++asked;
      heading.textContent = value ? "Searching…" : "Good places to start";
      try {
        if (!value) {
          const found = await invoke("examples", { action: "hub_suggested", request: { method: method() } });
          if (ask !== asked) return;
          list.replaceChildren(...found.suggested.map(item => pickRow(item.id, item.blurb)));
          return;
        }
        const found = await invoke("hub", { request: { action: "search", query: value } });
        if (ask !== asked) return;
        heading.textContent = found.results.length ? `Datasets for “${value}”` : "";
        list.replaceChildren(...found.results.map(item => pickRow(item.id, [
          item.downloads ? `${item.downloads.toLocaleString()} downloads` : "", item.license || "", item.gated ? "asks you to accept its terms" : "",
        ].filter(Boolean).join(" · "))));
        if (!found.results.length) list.append(element("p", `Nothing on Hugging Face matches “${value}”.`, "picker-empty"));
      } catch (error) {
        if (ask === asked) list.replaceChildren(say(String(error), "error"));
      }
    }
    let timer;
    box.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(() => void run(box.value.trim()), 300); });
    box.addEventListener("keydown", event => { if (event.key === "Enter") { event.preventDefault(); clearTimeout(timer); void run(box.value.trim()); } });
    void run(query);
    box.focus();
  }

  // One dataset: its match as example cards, the columns that can change, and how many to keep.
  async function showMatch(dataset, mapping = null, where = {}) {
    const ask = ++asked;
    // A new match for the same dataset keeps the old one on screen, dimmed, so nothing jumps.
    if (current?.dataset === dataset && panel.querySelector(".examples-hub-cards")) panel.classList.add("busy");
    else panel.replaceChildren(say(`Reading ${dataset}…`));
    let found;
    try {
      found = await invoke("examples", { action: "hub_match", request: { dataset, method: method(), mapping, ...where } });
    } catch (error) {
      if (ask !== asked) return;
      panel.classList.remove("busy");
      const back = button("Choose another", () => showSearch());
      panel.replaceChildren(say(String(error), "error"), back);
      return;
    }
    if (ask !== asked) return;
    panel.classList.remove("busy");
    current = found;
    const head = element("div", "", "examples-hub-head");
    const name = element("span", "", "picker-text");
    name.append(element("strong", dataset), element("span", [
      found.rows ? `${found.rows.toLocaleString()} rows` : "", found.split && found.split !== "train" ? `the ${found.split} split` : "",
      found.license && found.license !== "other" ? found.license : "",
    ].filter(Boolean).join(" · "), "picker-meta"));
    const other = button("Choose another", () => showSearch(), "flow-link");
    head.append(name, other);
    if (found.needs_access) {
      const open = button("Open on Hugging Face", () => invoke("open_hub_page", { url: found.url }).catch(() => {}));
      panel.replaceChildren(head, say("This dataset asks you to accept its terms first. Accept them on Hugging Face, sign in under Accounts, then choose it again."), open);
      return;
    }
    // Which column feeds each part, as a choice wherever there is one to make.
    const parts = METHOD_PARTS[method()] || METHOD_PARTS.sft;
    const matchBox = element("div", "", "examples-hub-match");
    if (found.mapping.chat) {
      matchBox.append(element("p", `From the conversations in “${found.mapping.chat}”: the last answer is what it learns, and the turns before it are the prompt.`, "training-hint"));
    } else {
      for (const part of parts) {
        const label = element("label", "", "examples-hub-part");
        const pick = element("select");
        const special = Object.keys(MATCH_WORDS).filter(key => found.mapping[part] === key);
        // Better and worse answers may be whole conversations; the last answer in each is used.
        const options = [...new Set([...special, ...found.columns, ...(part === "chosen" || part === "rejected" ? found.chat_columns : [])])];
        if (!found.mapping[part]) pick.append(Object.assign(element("option", "Choose a column"), { value: "" }));
        for (const option of options) {
          const choice = element("option", MATCH_WORDS[option] || option);
          choice.value = option;
          choice.selected = found.mapping[part] === option;
          pick.append(choice);
        }
        pick.addEventListener("change", () => void showMatch(dataset, { ...found.mapping, [part]: pick.value }, { config: found.config, split: found.split }));
        label.append(element("span", EXAMPLE_PARTS[part]), pick);
        matchBox.append(label);
      }
    }
    // The examples as they will be taught.
    const cards = element("div", "", "examples-hub-cards");
    for (const example of found.examples) {
      const card = element("div", "", "examples-hub-card");
      card.append(element("p", example.prompt, "examples-hub-prompt"));
      for (const part of parts.slice(1)) {
        const reply = element("p", "", "examples-hub-reply");
        if (parts.length > 2) reply.append(element("span", EXAMPLE_PARTS[part], "examples-hub-tag"));
        reply.append(element("span", example[part]));
        card.append(reply);
      }
      cards.append(card);
    }
    const status = found.missing.length
      ? say(`Choose which column holds ${found.missing.map(part => EXAMPLE_PARTS[part].toLowerCase()).join(" and ")}.`, "error")
      : !found.examples.length ? say("No row makes an example with this match. Choose other columns.", "error")
      : found.usable < found.checked ? say(`${found.checked - found.usable} of the first ${found.checked} rows are empty and will be left out.`) : null;
    // How many rows to keep, and saving them.
    const how = element("label", "", "examples-hub-part");
    const count = element("select");
    for (const value of [100, 1000, 5000].filter((value, index) => !found.rows || index === 0 || value <= found.rows * 2)) {
      const option = element("option", found.rows && value >= found.rows ? `All ${found.rows.toLocaleString()}` : value.toLocaleString());
      option.value = String(value);
      option.selected = value === 1000 || (found.rows && found.rows < 1000 && value === 100);
      count.append(option);
    }
    how.append(element("span", "How many examples"), count);
    const keep = button("", async () => {
      keep.disabled = true;
      keep.textContent = "Saving…";
      try {
        const saved = await invoke("examples", { action: "hub_save", request: {
          dataset, method: method(), mapping: found.mapping, config: found.config, split: found.split, limit: Number(count.value) } });
        panel.remove();
        onSaved(saved);
      } catch (error) {
        keep.disabled = false;
        keep.textContent = "Save the examples";
        panel.append(say(String(error), "error"));
      }
    }, "primary-action");
    keep.textContent = "Save the examples";
    keep.disabled = Boolean(found.missing.length || !found.examples.length);
    const actions = element("div", "", "example-actions");
    actions.append(how, button("Cancel", close), keep);
    panel.replaceChildren(...[head, matchBox, cards, status, actions].filter(Boolean));
  }

  panel.rematch = () => { if (current?.dataset && !current.needs_access) void showMatch(current.dataset, null, { config: current.config, split: current.split }); };
  showSearch();
  return panel;
}
