// Open/close every node of the idea tree, and open the node a link points to.
(() => {
  const tree = document.querySelector(".idea-tree");
  const button = document.getElementById("toggle-all");
  if (!tree || !button) return;
  const nodes = () => [...tree.querySelectorAll("details")];
  const sync = () => {
    button.textContent = nodes().every((d) => d.open) ? "Close all evidence" : "Open all evidence";
  };
  button.hidden = false;
  button.addEventListener("click", () => {
    const open = !nodes().every((d) => d.open);
    nodes().forEach((d) => { d.open = open; });
    sync();
  });
  tree.addEventListener("toggle", sync, true);
  const openTarget = () => {
    const id = decodeURIComponent(location.hash.slice(1));
    const target = id && document.getElementById(id);
    if (!target || !tree.contains(target)) return;
    for (let el = target; el && el !== tree; el = el.parentElement) {
      if (el.tagName === "DETAILS") el.open = true;
    }
    target.querySelector("summary")?.focus({ preventScroll: true });
  };
  window.addEventListener("hashchange", openTarget);
  openTarget();
  sync();
})();
