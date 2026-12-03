"use strict";

(() => {
  const companions = document.querySelector(".robot-companions");
  if (!companions || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  // Leave the artwork static when viewport observation is unavailable.
  if (!("IntersectionObserver" in window)) return;
  const observer = new IntersectionObserver((entries) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    companions.classList.add("is-visible");
    observer.disconnect();
  }, { threshold: 0.25 });
  observer.observe(companions);
})();
