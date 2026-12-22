// PaperMod bundles this file with Fuse on search pages only.
const box = document.getElementById("searchbox");
const input = document.getElementById("searchInput");
const results = document.getElementById("searchResults");
const status = box.querySelector('[role="status"]');
let index;

function excerpt(post, query) {
    const term = query.toLowerCase();
    if (post.summary && (post.title.toLowerCase().includes(term) || post.summary.toLowerCase().includes(term))) {
        return post.summary;
    }
    const offset = post.content.toLowerCase().indexOf(term);
    if (offset < 0) return post.summary;
    const before = post.content.slice(Math.max(0, offset - 36), offset);
    const after = post.content.slice(offset + query.length, offset + query.length + 80);
    // Keep fragments of the previous sentence or a TeX formula out of the preview.
    const lead = before.split(/[。！？$]|[.!?]\s/).pop().replace(/^[\s,，、:：;；]+/, "");
    const tail = after.split(/(?<=[。！？])|(?<=[.!?])\s|\$/)[0];
    const prefix = offset > before.length && lead === before ? "…" : "";
    const suffix = tail.length === 80 ? "…" : "";
    return prefix + lead + post.content.slice(offset, offset + query.length) + tail + suffix;
}

function highlight(element, text, query) {
    const at = text.toLowerCase().indexOf(query.toLowerCase());
    if (at < 0) {
        element.textContent = text;
        return;
    }
    const mark = document.createElement("mark");
    mark.textContent = text.slice(at, at + query.length);
    element.append(text.slice(0, at), mark, text.slice(at + query.length));
}

function search() {
    if (!index) return;
    const query = input.value.trim();
    const matches = query ? index.search(query) : [];
    results.replaceChildren();
    status.textContent = !query ? "" : matches.length
        ? status.dataset.results + " · " + matches.length
        : status.dataset.empty;
    for (const { item } of matches) {
        const row = document.createElement("li");
        const link = document.createElement("a");
        link.href = item.permalink;
        link.setAttribute("aria-label", item.title);
        highlight(link, item.title, query);
        const snippet = document.createElement("p");
        highlight(snippet, excerpt(item, query), query);
        link.append(snippet);
        row.append(link);
        results.append(row);
    }
}

async function loadIndex() {
    try {
        const response = await fetch("../index.json");
        if (!response.ok) throw new Error(response.statusText);
        index = new Fuse(await response.json(), {
            keys: [{ name: "title", weight: 3 }, "summary", "content", "tags", "categories"],
            ignoreLocation: true,
            threshold: 0.12
        });
        search();
    } catch {
        status.textContent = status.dataset.error;
    }
}

input.addEventListener("input", event => {
    if (!event.isComposing) search();
});
input.addEventListener("compositionend", search);
box.addEventListener("keydown", event => {
    if (event.isComposing) return;
    const row = event.target.closest("li");
    if (event.key === "Escape") {
        input.value = "";
        search();
        input.focus();
    } else if (event.key === "ArrowDown") {
        event.preventDefault();
        (row ? row.nextElementSibling : results.firstElementChild)?.firstElementChild.focus();
    } else if (event.key === "ArrowUp" && row) {
        event.preventDefault();
        (row.previousElementSibling?.firstElementChild || input).focus();
    } else if (event.key === "Enter" && event.target === input) {
        results.querySelector("a")?.click();
    }
});

input.focus();
loadIndex();
