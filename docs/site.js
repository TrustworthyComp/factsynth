"use strict";

// The same controls serve the full-width header and the uncropped comparison.
function bindPlayer(panel) {
  const video = document.getElementById(panel.dataset.video);
  panel.append(document.getElementById("media-controls").content.cloneNode(true));
  const play = panel.querySelector(".play");
  const track = panel.querySelector(".track");
  const time = panel.querySelector(".time");
  const screen = panel.querySelector(".screen");
  // Bundled clips have no audio track. Also silence user-selected files in fullscreen.
  video.muted = true;
  video.addEventListener("volumechange", () => {
    if (!video.muted) video.muted = true;
  });
  video.controls = false;
  panel.hidden = false;

  const format = seconds => Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
  function timeline(current, duration) {
    const totalSeconds = Math.round(duration);
    const elapsed = current >= duration ? totalSeconds : current;
    track.max = duration;
    track.value = current;
    track.style.setProperty("--pos", (100 * current / duration) + "%");
    track.setAttribute("aria-valuetext", format(elapsed) + " of " + format(totalSeconds));
    const total = document.createElement("span");
    total.textContent = " / " + format(totalSeconds);
    time.replaceChildren(format(elapsed), total);
  }
  function updatePlay() {
    play.setAttribute("aria-label", video.paused ? "Play video" : "Pause video");
    play.querySelector("path").setAttribute("d", video.paused
      ? "M5 2 18 10 5 18Z" : "M4 2h4v16H4zM12 2h4v16h-4z");
  }
  function reportError() {
    let link = panel.querySelector(".error");
    if (link) return;
    link = document.createElement("a");
    link.className = "error";
    link.href = video.src;
    link.textContent = "Playback unavailable. Open the video.";
    panel.append(link);
    for (const control of [play, track, time, screen]) control.hidden = true;
  }
  async function start() {
    try {
      await video.play();
    } catch (error) {
      if (error.name !== "AbortError") reportError();
    }
  }

  video.addEventListener("play", () => {
    for (const other of document.querySelectorAll("video")) {
      if (other !== video && (video.id === "launch" || other.id === "launch")) other.pause();
    }
    updatePlay();
  });
  video.addEventListener("pause", updatePlay);
  video.addEventListener("error", reportError);
  video.addEventListener("timeupdate", () => {
    if (video.duration) timeline(video.currentTime, video.duration);
  });
  play.addEventListener("click", () => video.paused ? start() : video.pause());
  track.addEventListener("input", () => {
    video.currentTime = track.valueAsNumber;
    timeline(track.valueAsNumber, track.max);
  });

  const fullScreen = video.requestFullscreen || video.webkitEnterFullscreen;
  screen.hidden = !fullScreen;
  screen.addEventListener("click", async () => {
    video.controls = true;
    try {
      await fullScreen.call(video);
    } catch {
      video.controls = false;
      screen.hidden = true;
    }
  });
  document.addEventListener("fullscreenchange", () => {
    video.controls = document.fullscreenElement === video;
  });
  video.addEventListener("webkitendfullscreen", () => { video.controls = false; });

  const update = () => timeline(video.currentTime, video.duration);
  if (video.readyState) update();
  video.addEventListener("loadedmetadata", update);
  if (video.error) reportError();

  return function changeSource(src, poster, position = 0, resume = false) {
    panel.querySelector(".error")?.remove();
    for (const control of [play, track, time]) control.hidden = false;
    screen.hidden = !fullScreen;
    video.pause();
    if (poster) video.poster = poster;
    else video.removeAttribute("poster");
    video.src = src;
    video.preload = "metadata";
    if (position > 0) video.currentTime = position;
    if (!position) {
      track.value = 0;
      track.style.setProperty("--pos", "0%");
      time.textContent = "0:00";
    }
    if (resume) start();
  };
}

// Flight 2 footage: https://www.nasa.gov/foia/nasa-e-libraries/headquarters-foia-library/
// Starship 2, video 2, part 1 (9.5 s onward). Original WildFakeBench ID: wly-YFGZbvA.
// Both edits run 195 frames at 24 fps. The NASA view shows the same flight
// from a separate camera, independent of the benchmark's 360° recording.
const launch = document.getElementById("launch");
const loadLaunch = bindPlayer(document.querySelector('[data-video="launch"]'));
const launchTools = document.querySelector(".launch-tools");
const versions = launchTools.querySelectorAll("button");
const launchClips = {
  ai: [launch.getAttribute("src"), launch.getAttribute("poster"), launch.getAttribute("aria-label")],
  real: ["assets/video/launch-nasa.mp4", "assets/video/launch-nasa.jpg", "Real footage of Starship Flight 2 lifting off, filmed from a different angle"]
};
for (const button of versions) {
  button.addEventListener("click", () => {
    if (button.getAttribute("aria-pressed") === "true") return;
    const key = button.dataset.launch;
    const [file, poster, description] = launchClips[key];
    for (const option of versions) option.setAttribute("aria-pressed", option === button);
    launch.setAttribute("aria-label", description);
    loadLaunch(file, poster, launch.ended ? 0 : launch.currentTime, !launch.paused);
  });
}
launchTools.hidden = false;

const source = document.getElementById("source");
const sample = document.getElementById("sample");
const sourcePanel = document.querySelector('[data-video="source"]');
const loadSource = bindPlayer(sourcePanel);
const loadSample = bindPlayer(document.querySelector('[data-video="sample"]'));
const watermark = document.getElementById("watermark");
const clips = document.querySelector(".clips");
const comparison = document.querySelector(".comparison");
const picker = document.querySelector(".local-copy");
const fileInput = document.getElementById("choose-source");
const fileMessage = picker.querySelector('[role="status"]');

// IDs are strings. FakeSV IDs exceed JavaScript's safe integer range.
// Original reports are local-only. The public download contains generated pairs.
const stories = {
  alaska: {
    vid: "7051110607449263398",
    caption: "Ultraviolet footage shows how caribou can spot a wolf against the snow.",
    description: "Wolves and caribou in Alaska, seen in visible and ultraviolet light",
    original: ["assets/video/originals/7051110607449263398.mp4", "assets/video/originals/7051110607449263398.jpg"],
    marked: ["assets/video/alaska-marked.mp4", "assets/video/alaska-marked.jpg"],
    unmarked: ["assets/video/alaska.mp4", "assets/video/alaska.jpg"]
  },
  shantou: {
    vid: "7030728031652138273",
    caption: "A woman distracts a jewelry store clerk in Shantou and steals a gold necklace.",
    description: "A necklace theft at a jewelry counter in Shantou",
    original: ["assets/video/originals/7030728031652138273.mp4", "assets/video/originals/7030728031652138273.jpg"],
    marked: ["assets/video/shantou-marked.mp4", "assets/video/shantou-marked.jpg"],
    unmarked: ["assets/video/shantou.mp4", "assets/video/shantou.jpg"]
  }
};
const localPreview = location.protocol === "file:" ||
  ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
let story;

function toggleSource(available) {
  source.hidden = sourcePanel.hidden = !available;
  picker.hidden = available;
}

function showGenerated(keepPosition) {
  const marked = watermark.checked;
  const position = keepPosition ? sample.currentTime : 0;
  const resume = keepPosition && !sample.paused;
  sample.setAttribute("aria-label", story.description + (marked ? ", AI-generated with watermark" : ", AI-generated without watermark"));
  loadSample(...(marked ? story.marked : story.unmarked), position, resume);
}

function showStory(button) {
  story = stories[button.dataset.clip];
  for (const option of clips.children) option.setAttribute("aria-pressed", option === button);
  comparison.classList.toggle("portrait", button.dataset.clip === "shantou");
  document.getElementById("story-caption").textContent = story.caption;
  document.getElementById("story-id").textContent = "FakeSV / " + story.vid;
  document.getElementById("source-file").textContent = story.vid + ".mp4";
  fileMessage.textContent = "";
  source.pause();
  source.setAttribute("aria-label", story.description + ", original FakeSV report");
  if (story.localURL || localPreview) {
    toggleSource(true);
    if (story.localURL) loadSource(story.localURL);
    else loadSource(...story.original);
  } else {
    toggleSource(false);
  }
  showGenerated(false);
}

// If the local originals are absent, users can choose an authorized file by ID.
// Blob URLs stay inside this tab and never send the video to a server.
source.addEventListener("error", () => toggleSource(false));
picker.querySelector("button").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  fileInput.value = "";
  if (file.name !== story.vid + ".mp4") {
    fileMessage.textContent = "Choose the file with the matching video ID.";
    return;
  }
  if (story.localURL) URL.revokeObjectURL(story.localURL);
  story.localURL = URL.createObjectURL(file);
  toggleSource(true);
  loadSource(story.localURL);
});
clips.hidden = false;
watermark.checked = true;
for (const button of clips.children) {
  button.addEventListener("click", () => {
    if (button.getAttribute("aria-pressed") !== "true") showStory(button);
  });
}
watermark.addEventListener("change", () => showGenerated(true));
showStory(clips.querySelector('[aria-pressed="true"]'));

// Keep paper figures in the flow of the article, including when zoomed.
for (const figure of document.querySelectorAll(".paper-figure")) {
  const frame = figure.querySelector(".paper-image");
  const image = frame.querySelector("img");
  const zoom = document.createElement("button");
  zoom.type = "button";
  zoom.setAttribute("aria-pressed", "false");
  zoom.setAttribute("aria-label", "Zoom image. " + image.alt);
  zoom.title = "Zoom image";
  image.replaceWith(zoom);
  zoom.append(image);
  zoom.addEventListener("click", event => {
    const bounds = image.getBoundingClientRect();
    const x = event.detail ? (event.clientX - bounds.left) / bounds.width : .5;
    const y = event.detail ? (event.clientY - bounds.top) / bounds.height : .5;
    const enlarged = zoom.getAttribute("aria-pressed") !== "true";
    zoom.setAttribute("aria-pressed", enlarged);
    if (enlarged) {
      frame.scrollTo(x * image.width - frame.clientWidth / 2, y * image.height - frame.clientHeight / 2);
    }
  });
  figure.addEventListener("toggle", () => {
    if (!figure.open) zoom.setAttribute("aria-pressed", "false");
  });
}

const copy = document.getElementById("copy");
copy.hidden = false;
copy.addEventListener("click", async () => {
  const citation = document.getElementById("bibtex");
  const feedback = document.querySelector(".copy-feedback");
  try {
    await navigator.clipboard.writeText(citation.textContent);
    feedback.textContent = "BibTeX copied.";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    feedback.textContent = "Citation selected. Use your device’s Copy command to copy it.";
  }
});
