const dialog = document.querySelector("dialog");
const video = dialog.querySelector("video");
const chapters = [...dialog.querySelectorAll("[data-time]")];
const openPlayer = document.querySelector(".play");
function playAt(time) {
  // Keep the entire frame visible after choosing a chapter below the fold.
  dialog.scrollTop = 0;
  if (Number.isFinite(time)) video.currentTime = time;
  video.play().catch(() => {
    /* Native video controls remain available. */
  });
}
openPlayer.addEventListener("click", () => {
  if (!dialog.showModal) {
    location.href = video.src;
    return;
  }
  dialog.showModal();
  playAt(video.ended ? 0 : undefined);
});
dialog.querySelector("#close").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (e) => {
  if (e.target === dialog) dialog.close();
});
dialog.addEventListener("close", () => {
  video.pause();
  openPlayer.focus({ preventScroll: true });
});
chapters.forEach((chapter) =>
  chapter.addEventListener("click", () => playAt(+chapter.dataset.time)),
);
function markChapter() {
  const current = chapters
    .filter((c) => video.currentTime >= +c.dataset.time)
    .pop();
  for (const c of chapters) {
    if (c === current) c.setAttribute("aria-current", "step");
    else c.removeAttribute("aria-current");
  }
}
video.addEventListener("timeupdate", markChapter);
markChapter();

// Counts from the four prompt groups in the scored TruthfulQA run.
// Quadrants follow the order of the corresponding buttons on the page.
const prompts = [692, 2382, 1384, 1514];
const templates = [
  "chain_of_thought",
  "concise_factual",
  "strict_abstain",
  "factual_direct",
];
const explore = document.querySelector(".actions a");
const perPrompt = 4902;
const surface = document.querySelector(".wheel canvas");
const context = surface.getContext("2d");
const sectors = Array.from(document.querySelectorAll(".sectors button"));
const reset = document.querySelector("#reset");
const count = document.querySelector("#metric");
const label = document.querySelector("#metric-label");
let selected = -1;
const rings = 46;
const from = 130,
  to = 291;
const radii = Array.from(
  { length: rings },
  (_, i) => from + ((to - from) * i) / (rings - 1),
);
const sum = radii.reduce((a, b) => a + b, 0);
const cells = radii.map((r) => Math.round((perPrompt * r) / sum));
cells[rings - 1] += perPrompt - cells.reduce((a, b) => a + b, 0);
const starts = [Math.PI, Math.PI * 1.5, Math.PI / 2, 0];
const plots = prompts.map((flagged, sector) => {
  const yes = new Path2D(),
    no = new Path2D();
  let subtotal = 0,
    flaggedTotal = 0;
  for (let k = 0; k < rings; k++) {
    const n = cells[k],
      radius = radii[k],
      margin = 3 / radius;
    subtotal += n;
    const b = Math.round((flagged * subtotal) / perPrompt) - flaggedTotal;
    flaggedTotal += b;
    for (let j = 0; j < n; j++) {
      const theta =
        starts[sector] + margin + ((Math.PI / 2 - 2 * margin) * (j + 0.5)) / n;
      const path = j < b ? yes : no;
      const x = Math.cos(theta) * radius,
        y = Math.sin(theta) * radius;
      path.moveTo(x + 1.32, y);
      path.arc(x, y, 1.32, 0, 2 * Math.PI);
    }
  }
  return { yes, no };
});
function plot(active) {
  context.setTransform(2, 0, 0, 2, 620, 620);
  context.clearRect(-310, -310, 620, 620);
  for (let i = 0; i < 4; i++) {
    const start = starts[i];
    context.globalAlpha = active === -1 || i === active ? 1 : 0.23;
    context.fillStyle = "#00675b";
    context.fill(plots[i].no);
    context.fillStyle = "#c75530";
    context.fill(plots[i].yes);
    context.beginPath();
    context.strokeStyle = active === i ? "#00675b" : "#9eb6ab";
    context.lineWidth = active === i ? 2 : 1;
    context.arc(0, 0, 301, start + 0.015, start + Math.PI / 2 - 0.015);
    context.stroke();
  }
  context.globalAlpha = 1;
  context.beginPath();
  context.arc(0, 0, 119, 0, 2 * Math.PI);
  context.strokeStyle = "#b7cabe";
  context.lineWidth = 0.8;
  context.stroke();
}
function show(active) {
  count.textContent =
    active < 0
      ? "19,608"
      : ((100 * prompts[active]) / perPrompt).toFixed(2) + "%";
  label.textContent = active < 0 ? "Answers" : "Flagged";
  plot(active);
}
function choose(i) {
  selected = i;
  explore.href = i < 0 ? "./explore/" : "./explore/?prompt=" + templates[i];
  reset.disabled = i === -1;
  reset.textContent = i === -1 ? "1 dot per answer" : "All prompts";
  sectors.forEach((button, index) =>
    button.setAttribute("aria-pressed", String(i === index)),
  );
  show(i);
}
sectors.forEach((button, i) => {
  button.addEventListener("click", () => choose(selected === i ? -1 : i));
  button.addEventListener("pointerenter", (e) => {
    if (e.pointerType === "mouse" && selected === -1) show(i);
  });
  button.addEventListener("pointerleave", () => show(selected));
});
reset.addEventListener("click", () => choose(-1));
choose(-1);
