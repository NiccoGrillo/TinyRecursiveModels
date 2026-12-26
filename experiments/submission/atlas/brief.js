(() => {
  "use strict";
  const all = selector => [...document.querySelectorAll(selector)];
  const target = document.getElementById("target");
  const routes = new Map([
    ["benchmark","benchmark"], ["main","benchmark"], ["next","next"],
    ["mix1",document.getElementById("matched") ? "matched" : "mix"], ["cooperative/coverage","mix"], ["cooperative/c6","c6"], ["cooperative/repeats","c6"]
  ]);
  const widthResults = document.getElementById("w1-results");
  if (widthResults) routes.set("w1", "next");
  const retries = document.getElementById("c9-retries");
  if (retries) routes.set("c9-retries", "benchmark");
  let choice = "4+4";
  function updateMix() {
    for (const button of all("[data-choice]"))
      button.setAttribute("aria-pressed", String(button.dataset.choice === choice));
    for (const view of all("[data-mix]"))
      view.hidden = view.dataset.mix !== choice || view.dataset.metric !== target.value;
  }
  for (const button of all("[data-choice]")) button.addEventListener("click", () => {
    choice = button.dataset.choice;
    updateMix();
  });
  target.addEventListener("change", updateMix);
  function route(event) {
    const key = location.hash.slice(1) || "benchmark";
    if (key === "content") {
      document.getElementById("content").focus();
      return;
    }
    // Preserve older notebook bookmarks, including the selected comparison.
    if (!routes.has(key) && /^(archive|log|plan|jobs|scoreboard|study|program|cooperative|robustness|papers|reference)(\/|$)/.test(key)) {
      location.replace("Parallel-Hypotheses-Archive.html" + location.hash);
      return;
    }
    const current = routes.get(key) || "benchmark";
    for (const page of all("[data-page]")) page.hidden = page.id !== current;
    for (const link of all("nav a, .subnav a")) {
      const match = link.closest("nav") ? (routes.get(link.hash.slice(1)) === current || (current === "mix" && link.hash === "#mix1")) : link.hash === location.hash;
      if (match) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    const repeats = key === "cooperative/repeats";
    document.getElementById("repeats").hidden = !repeats;
    document.getElementById("rescue").hidden = repeats;
    document.title = (repeats ? "Repeated errors" : document.querySelector("nav a[aria-current]").textContent) + " · Parallel Hypotheses";
    if (event) {
      document.getElementById("content").focus({preventScroll:true});
      window.scrollTo(0,0);
    }
    if (key === "w1" && widthResults) widthResults.scrollIntoView({block:"start"});
    if (key === "c9-retries" && retries) {
      retries.open = true;
      retries.scrollIntoView({block:"start"});
    }
  }
  window.addEventListener("hashchange", route);
  updateMix();
  route();
})();
