// Build a small, offline Markdown dialect with DOM nodes. Model HTML is text.
export function el(tag, value, cls) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (cls) node.className = cls;
  return node;
}
const mathNS = "http://www.w3.org/1998/Math/MathML";
function mathNode(tag, value) {
  const n = document.createElementNS(mathNS, tag);
  if (value) n.textContent = value;
  return n;
}
function formula(text) {
  const atoms = text.match(/\\[A-Za-z]+|\d+(?:\.\d+)?|[A-Za-z]|[^\s]/g) || [];
  const symbols = {tau:"τ",alpha:"α",beta:"β",pi:"π",times:"×",cdot:"·",le:"≤",ge:"≥",approx:"≈",sum:"∑"};
  let i = 0;
  function atom(depth) {
    const v = atoms[i++];
    if (!v || depth > 40) return mathNode("mtext",v || "");
    if (v === "{") return row(depth + 1);
    if (v === "\\frac" || v === "\\sqrt") {
      const n = mathNode(v === "\\frac" ? "mfrac" : "msqrt");
      n.append(atom(depth + 1));
      if (v === "\\frac") n.append(atom(depth + 1));
      return n;
    }
    return mathNode(/^\d/.test(v) ? "mn" : /^[a-z\\]/i.test(v) ? "mi" : "mo",symbols[v.slice(1)] || v);
  }
  function row(depth) {
    const n = mathNode("mrow");
    while (i < atoms.length) {
      if (atoms[i] === "}") { i++; break; }
      let base = atom(depth);
      while (i < atoms.length && (atoms[i] === "^" || atoms[i] === "_")) {
        const next = mathNode(atoms[i++] === "^" ? "msup" : "msub");
        next.append(base,atom(depth + 1));
        base = next;
      }
      n.append(base);
    }
    return n;
  }
  const wrapper = mathNode("math");
  wrapper.setAttribute("aria-label",text);
  wrapper.append(row(0));
  return wrapper;
}
// Walk token offsets in document order so the highlight is applied inside
// links, emphasis, code blocks and table cells without exposing Markdown markup.
function textWriter(tokens) {
  if (!tokens) return (parent, text) => parent.append(text);
  let i = 0, start = 0;
  return (parent, text, offset) => {
    const end = offset + text.length;
    while (i < tokens.length && offset < end) {
      const [piece, meta] = tokens[i];
      const next = start + piece.length;
      if (next <= offset) { start = next; i++; continue; }
      const stop = Math.min(end, next);
      const node = el("span", piece.slice(offset - start, stop - start), meta.source);
      if (meta.source) node.title = meta.source + " · " + Math.round(meta.round_ms) + " ms · step " + meta.draft_step;
      parent.append(node);
      offset = stop;
    }
  };
}
function inline(parent, text, offset, write) {
  const rx = /(\x60[^\x60\n]+\x60|\*\*[^*\n]+\*\*|\*[^*\n]+\*|\$[^$\n]+\$|\\\(.+?\\\)|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/g;
  let i = 0;
  for (const m of text.matchAll(rx)) {
    write(parent, text.slice(i,m.index), offset+i);
    const s = m[0], pos = offset + m.index;
    if (s[0] === "[" ) {
      const cut = s.indexOf("]("), link = el("a");
      link.href = s.slice(cut+2,-1); link.target = "_blank"; link.rel = "noopener noreferrer";
      write(link, s.slice(1,cut), pos+1);
      parent.append(link);
    } else if (s[0] === "$" || s[0] === "\\") {
      parent.append(formula(s[0] === "$" ? s.slice(1,-1) : s.slice(2,-2)));
    } else {
      const n = s.startsWith("**") ? 2 : 1;
      const part = el(n === 2 ? "strong" : s[0] === "*" ? "em" : "code");
      write(part, s.slice(n,-n), pos+n);
      parent.append(part);
    }
    i = m.index+s.length;
  }
  write(parent, text.slice(i), offset+i);
}
async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
  const field = el("textarea"); field.value = text; document.body.append(field);
  field.select(); const done = document.execCommand("copy"); field.remove();
  if (!done) throw Error("Copy unavailable");
}
// Highlight only recognized Python fences. Keep the original text and
// model provenance intact, including partial lines during streaming.
function pythonCode(body, text) {
  const lex = /#[^\n]*|"""[\s\S]*?(?:"""|$)|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b(?:def|class|async|await|import|from|as|for|in|while|if|elif|else|try|except|finally|raise|return|yield|with|and|or|not|is|break|continue|pass|True|False|None)\b|\b\d+(?:\.\d+)?\b|\b[a-zA-Z_]\w*(?=\()/g;
  let cursor = 0;
  for (const {0: part, index} of text.matchAll(lex)) {
    const token = part.startsWith("#") ? "comment" : /^['"]/.test(part) ? "string" :
      /^\d/.test(part) ? "number" : text[index + part.length] === "(" ? "call" : "keyword";
    body.append(text.slice(cursor, index), el("span", part, "py-" + token));
    cursor = index + part.length;
  }
  body.append(text.slice(cursor));
}

export function markdown(text, tokens = null) {
  const out = document.createDocumentFragment(), lines = text.split("\n");
  const write = textWriter(tokens);
  const fence = "\x60\x60\x60";
  let offset = 0, list = null;
  const offsets = lines.map(line => {
    const start = offset;
    offset += line.length + 1;
    return start;
  });
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i], start = offsets[i];
    if (line.startsWith(fence)) {
      const code = [], body = el("code");
      const codeStart = start + line.length + 1;
      while (++i < lines.length && !lines[i].startsWith(fence)) code.push(lines[i]);
      const pre = el("pre"), btn = el("button","Copy"), source = code.join("\n");
      btn.onclick = async () => { try {await copyText(source); btn.textContent="Copied";} catch {btn.textContent="Select to copy";} };
      if (!tokens && /^py(?:thon)?$/i.test(line.slice(3).trim())) pythonCode(body, source);
      else write(body, source, codeStart);
      pre.append(btn, body); out.append(pre); list = null; continue;
    }
    if (line.includes("|") && /^\s*\|?\s*:?-{3,}/.test(lines[i+1] || "")) {
      const table = el("table");
      function cells(index, tag) {
        const tr = el("tr"), s = lines[index], leading = s.match(/^\s*\|?/)[0].length;
        const content = s.slice(leading).trimEnd().replace(/\|$/, "");
        let pos = offsets[index] + leading;
        for (const value of content.split("|")) {
          const cell = el(tag), label = value.trim();
          inline(cell, label, pos+value.indexOf(label), write); tr.append(cell);
          pos += value.length + 1;
        }
        table.append(tr);
      }
      cells(i,"th"); i++;
      while (i+1 < lines.length && lines[i+1].includes("|")) cells(++i,"td");
      out.append(table); list = null; continue;
    }
    const item = line.match(/^\s*(?:([-*])|\d+[.)])\s+(.+)/);
    if (item) {
      const tag = item[1] ? "UL" : "OL";
      if (list?.tagName !== tag) {list=el(tag); out.append(list);}
      const li = el("li"); inline(li, item[2], start+line.length-item[2].length, write); list.append(li); continue;
    }
    list = null;
    if (!line.trim()) continue;
    const head = line.match(/^(#{1,5})\s+(.+)/);
    const node = el(head ? "h"+Math.min(4,head[1].length+1) : "p");
    const content = head ? head[2] : line;
    inline(node, content, start+line.length-content.length, write); out.append(node);
  }
  return out;
}
function traceField(body, label, value, limit = Infinity) {
  const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  const preview = text.length > limit ? text.slice(0, limit) + "\n[truncated]" : text;
  body.append(el("span", label, "trace-label"), el("pre", preview));
}

export function activityLog() {
  const root = el("details", undefined, "trace"), summary = el("summary");
  const steps = el("div", undefined, "trace-body"), plots = el("div", undefined, "plots");
  root.hidden = true;
  root.append(summary, steps);
  const pending = new Map(), names = [];
  let elapsed = 0, failures = 0;

  function finish(key, result) {
    const call = pending.get(key);
    if (!call) return;
    pending.delete(key);
    elapsed += performance.now() - call.start;
    const {image, artifacts, ...output} = result;
    if (output.error || output.timed_out || output.returncode) failures++;
    if (typeof output.text === "string") {
      try { output.text = JSON.parse(output.text); } catch { /* Plain text result. */ }
    }
    traceField(call.row, "Output", output, 2200);
    for (const artifact of artifacts?.length ? artifacts : image ? [{image}] : []) {
      if (!/^data:image\/(png|svg\+xml);base64,/.test(artifact.image)) continue;
      const plot = el("img");
      plot.src = artifact.image;
      plot.alt = artifact.name || ("Plot generated by " + call.name);
      plots.append(plot);
    }
    if (!pending.size) {
      summary.textContent = names.length + (names.length === 1 ? " tool call" : " tool calls")
        + " · " + names.join(", ") + " · " + (elapsed / 1000).toFixed(1) + "s"
        + (failures ? " · " + failures + " failed" : "");
      root.open = false;
    }
  }

  function step(event) {
    const key = event.iteration + "/" + event.name;
    if (event.kind === "tool_call") {
      const row = el("section");
      row.append(el("strong", event.name));
      traceField(row, "Arguments", event.arguments);
      steps.append(row);
      names.push(event.name.split("__").pop());
      pending.set(key, {row, name:event.name, start:performance.now()});
      summary.textContent = "Running " + event.name + "…";
      root.hidden = false;
    } else if (event.kind === "tool_result") {
      finish(key, event.result);
    }
  }
  function interrupt() {
    for (const key of pending.keys()) finish(key, {error:"Tool stream interrupted"});
  }
  return {root, plots, step, interrupt};
}
