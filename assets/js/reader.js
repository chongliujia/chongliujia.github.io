(() => {
    const content = document.querySelector(".post-single .post-content");
    if (!content) return;

    const messages = document.currentScript.dataset;
    for (const code of content.querySelectorAll("pre > code")) {
        if (code.closest(".mermaid-diagram, .lntd:first-child")) continue;
        const tools = document.createElement("span");
        tools.className = "code-tools";
        tools.textContent = code.dataset.lang || "";
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = messages.copy;
        button.setAttribute("aria-live", "polite");
        tools.append(button);
        code.before(tools);

        let reset;
        button.addEventListener("click", async () => {
            clearTimeout(reset);
            try {
                await navigator.clipboard.writeText(code.textContent);
                button.textContent = messages.copied;
            } catch {
                // Leave only the code selected if clipboard access is unavailable.
                const selection = window.getSelection();
                selection.selectAllChildren(code);
                button.textContent = messages.failed;
            }
            reset = setTimeout(() => { button.textContent = messages.copy; }, 2000);
        });
    }

    const sizes = document.querySelector(".reader-size");
    if (sizes) {
        const buttons = [...sizes.querySelectorAll("button")];
        const key = "reader-size";
        function setSize(value) {
            content.dataset.size = value;
            for (const button of buttons) {
                button.setAttribute("aria-pressed", button.dataset.size === value);
            }
        }
        let saved;
        try { saved = localStorage.getItem(key); } catch {}
        setSize(buttons.some(button => button.dataset.size === saved) ? saved : "medium");
        sizes.hidden = false;
        for (const button of buttons) {
            button.addEventListener("click", () => {
                setSize(button.dataset.size);
                try { localStorage.setItem(key, button.dataset.size); } catch {}
            });
        }
    }

    const progress = document.querySelector(".reading-progress");
    const toc = document.querySelector(".reader-outline details");
    const panel = toc?.querySelector(".inner");
    const sections = [...document.querySelectorAll("#TableOfContents a[href^='#']")].map(link => ({
        link,
        heading: document.getElementById(decodeURIComponent(link.hash.slice(1)))
    })).filter(section => section.heading);
    const wide = matchMedia("(min-width: 80rem)");
    if (toc) {
        const initiallyOpen = toc.open;
        const adjust = () => { toc.open = wide.matches || initiallyOpen; };
        adjust();
        wide.addEventListener("change", adjust);
    }

    let active;
    let frame;
    function update() {
        frame = null;
        const end = content.getBoundingClientRect().bottom + scrollY - innerHeight;
        const fraction = end <= 0 ? 1 : Math.min(1, Math.max(0, scrollY / end));
        const current = sections.findLast(({ heading }) => heading.getBoundingClientRect().top <= 96);
        if (progress) progress.style.transform = "scaleX(" + fraction + ")";
        if (active === current?.link) return;
        active?.removeAttribute("aria-current");
        active = current?.link;
        if (!active) return;
        active.setAttribute("aria-current", "location");
        if (wide.matches && toc.open) {
            const box = panel.getBoundingClientRect();
            const item = active.getBoundingClientRect();
            if (item.top < box.top || item.bottom > box.bottom) {
                panel.scrollTop += item.top - box.top - box.height / 3;
            }
        }
    }
    function schedule() {
        if (!frame) frame = requestAnimationFrame(update);
    }
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    // Recalculate after images, diagrams, fonts or expanded chapters change the layout.
    new ResizeObserver(schedule).observe(content.closest(".post-single"));
    schedule();
})();
