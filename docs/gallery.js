const dialog = document.querySelector("#image-lightbox");
const dialogImage = dialog.querySelector(".lightbox-image");
const dialogCaption = dialog.querySelector(".lightbox-caption");
const closeButton = dialog.querySelector(".lightbox-close");

// Pre-audit guard: strictly exclude anything inside .compare-showcase from lightbox triggers.
const lightboxImages = Array.from(
  document.querySelectorAll(
    ".historical-flow img, .walkthrough-grid img, .gallery article > img",
  ),
).filter((image) => !image.closest(".compare-showcase"));

let activeImage = null;

function openLightbox(image) {
  if (!image || image.closest(".compare-showcase")) {
    return;
  }
  activeImage = image;
  dialogImage.src = image.currentSrc || image.src;
  dialogImage.alt = image.alt;
  dialogCaption.textContent = image.alt;
  document.body.classList.add("lightbox-open");
  dialog.showModal();
  closeButton.focus();
}

function closeLightbox() {
  dialog.close();
}

for (const image of lightboxImages) {
  image.classList.add("lightbox-trigger");
  image.tabIndex = 0;
  image.setAttribute("role", "button");
  image.setAttribute("aria-haspopup", "dialog");
  image.setAttribute("aria-label", `Open full-size image: ${image.alt}`);
  image.addEventListener("click", () => openLightbox(image));
  image.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openLightbox(image);
    }
  });
}

closeButton.addEventListener("click", closeLightbox);
dialog.addEventListener("click", (event) => {
  if (event.target === dialog) {
    closeLightbox();
  }
});
dialog.addEventListener("close", () => {
  const trigger = activeImage;
  document.body.classList.remove("lightbox-open");
  dialogImage.removeAttribute("src");
  activeImage = null;
  window.requestAnimationFrame(() => trigger?.focus());
});

// Interactive before/after comparison slider & dual-view magnifying loupe
const SCENES = {
  "05_new1_parking": {
    id: "05_new1_parking",
    title: "Parking (33 / B2)",
    width: 512,
    height: 512,
    assets: {
      blurred: "assets/slider/05_new1_parking/blurred.webp",
      result: "assets/slider/05_new1_parking/result.webp",
      noisy: "assets/slider/05_new1_parking/noisy.webp",
      reference: null,
    },
    metrics: [
      { label: "Metric", value: "No-reference proxy" },
      { label: "Objective", value: "0.707996" },
    ],
    note: 'Ringing-aware reconstruction: 35% regional restoration plus up to 65% confidence-guided denoised noisy structure; recovers pillar signage "33 / B2" without generative synthesis.',
    pins: [
      { label: 'Pillar signage "33 / B2"', x: 45, y: 31 },
      { label: "White sedan wheels & grille", x: 74, y: 41 },
      { label: "Foreground mirror vs background depth", x: 48, y: 77 },
    ],
  },
  "mat3-living-room": {
    id: "mat3-living-room",
    title: "Living Room (Mat3)",
    width: 512,
    height: 512,
    assets: {
      blurred: "assets/slider/mat3-living-room/blurred.webp",
      result: "assets/slider/mat3-living-room/result.webp",
      noisy: "assets/slider/mat3-living-room/noisy.webp",
      reference: null,
    },
    metrics: [
      { label: "Proxy score", value: "0.874256" },
      { label: "Proxy SSIM", value: "0.919059" },
    ],
    note: "Authorized Hyeon Sang Jeon living-room scene (selected HPO preset). No clean ground truth: proxy score and proxy SSIM use the registered, denoised noisy auxiliary, not PSNR.",
    pins: [
      { label: "Wall outlets & console edge", x: 64, y: 54 },
      { label: "Wall seam & TV bezel", x: 58, y: 42 },
      { label: "Foreground speaker depth plane", x: 10, y: 70 },
    ],
  },
  "02_building_low_light": {
    id: "02_building_low_light",
    title: "Low-Light Building",
    width: 512,
    height: 396,
    assets: {
      blurred: "assets/slider/02_building_low_light/blurred.webp",
      result: "assets/slider/02_building_low_light/result.webp",
      noisy: "assets/slider/02_building_low_light/noisy.webp",
      reference: null,
    },
    metrics: [
      { label: "Metric", value: "No-reference proxy" },
      { label: "Objective", value: "0.640904" },
    ],
    note: 'Historical low-light exterior scene with Korean signage "여기는 3층입니다". Reported value is a conservative no-reference proxy objective, not PSNR or SSIM.',
    pins: [
      { label: 'Hangul banner "여기는 3층입니다"', x: 54, y: 44 },
      { label: "Glass-block window grid", x: 28, y: 51 },
      { label: "Night tree branches", x: 22, y: 20 },
    ],
  },
  "01_df2_object_motion": {
    id: "01_df2_object_motion",
    title: "Object Motion (DF2)",
    width: 512,
    height: 512,
    assets: {
      blurred: "assets/slider/01_df2_object_motion/blurred.webp",
      result: "assets/slider/01_df2_object_motion/result.webp",
      noisy: "assets/slider/01_df2_object_motion/noisy.webp",
      reference: null,
    },
    metrics: [
      { label: "Metric", value: "No-reference proxy" },
      { label: "Objective", value: "0.632649" },
    ],
    note: "Static Heineken/TRIMBACH labels alongside a moving foreground Lego cart. Disclosed deterministic σ=0.02 Gaussian noise is added to the auxiliary for visible separation.",
    pins: [
      { label: 'Bottle label "TRIMBACH"', x: 78, y: 49 },
      { label: 'Can label "Heineken"', x: 18, y: 56 },
      { label: "Moving foreground Lego wheels", x: 63, y: 84 },
    ],
  },
  "gopro-flower": {
    id: "gopro-flower",
    title: "GoPro Flower (Ref)",
    width: 384,
    height: 216,
    assets: {
      blurred: "assets/slider/gopro-flower/blurred.webp",
      result: "assets/slider/gopro-flower/result.webp",
      noisy: "assets/slider/gopro-flower/noisy.webp",
      reference: "assets/slider/gopro-flower/reference.webp",
    },
    metrics: [
      { label: "Blurred → Result PSNR", value: "28.331 → 25.370" },
      { label: "SSIM", value: "0.8816" },
      { label: "Objective", value: "0.694603" },
    ],
    note: 'Reference-backed external GoPro-derived benchmark (CC BY 4.0). Toggle "Restored vs Ground Truth" to inspect directly against the published reference frame.',
    pins: [
      { label: "Central hibiscus petals", x: 48, y: 58 },
      { label: "Upper-right blossom edges", x: 74, y: 18 },
    ],
  },
};

function initCompareWorkbench() {
  const showcase = document.querySelector(".compare-showcase");
  if (!showcase) {
    return;
  }

  const stageEl = showcase.querySelector("[data-compare-stage]");
  const beforeImg = showcase.querySelector("[data-compare-before]");
  const afterImg = showcase.querySelector("[data-compare-after]");
  const beforeBadge = showcase.querySelector("[data-label-before]");
  const afterBadge = showcase.querySelector("[data-label-after]");
  const reticleEl = showcase.querySelector("[data-compare-reticle]");
  const stagePinsEl = showcase.querySelector("[data-stage-pins]");

  const rangeInput = showcase.querySelector("#compare-range");
  const splitReadout = showcase.querySelector("[data-split-readout]");
  const sceneTabs = Array.from(showcase.querySelectorAll(".scene-tab"));
  const pairButtons = Array.from(showcase.querySelectorAll("[data-pair-mode]"));
  const refPairButton = showcase.querySelector('[data-pair-mode="result-reference"]');

  const sceneTitleEl = showcase.querySelector("[data-scene-title]");
  const sceneDimsEl = showcase.querySelector("[data-scene-dims]");
  const sceneMetricsEl = showcase.querySelector("[data-scene-metrics]");
  const sceneNoteEl = showcase.querySelector("[data-scene-note]");

  const zoomButtons = Array.from(showcase.querySelectorAll("[data-zoom]"));
  const pinToggleBtn = showcase.querySelector("[data-pin-toggle]");
  const loupeCoordsEl = showcase.querySelector("[data-loupe-coords]");
  const loupePanesEl = showcase.querySelector("[data-loupe-panes]");
  const loupeOffNote = showcase.querySelector("[data-loupe-off-note]");
  const loupeBeforeEl = showcase.querySelector("[data-loupe-before]");
  const loupeAfterEl = showcase.querySelector("[data-loupe-after]");
  const loupeBeforeLabel = showcase.querySelector("[data-loupe-before-label]");
  const loupeAfterLabel = showcase.querySelector("[data-loupe-after-label]");

  const calloutChipsEl = showcase.querySelector("[data-callout-chips]");
  const liveRegion = showcase.querySelector("[data-compare-live]");

  const state = {
    sceneId: "05_new1_parking",
    pairMode: "blurred-result",
    split: 50,
    zoom: 3,
    loupeX: 45,
    loupeY: 31,
    pinned: false,
    activePinIndex: 0,
  };

  let dragging = false;
  let dragStartX = 0;
  let dragStartY = 0;

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function getActivePair(scene) {
    if (state.pairMode === "result-reference" && scene.assets.reference) {
      return {
        beforeSrc: scene.assets.result,
        afterSrc: scene.assets.reference,
        beforeBadge: "Left · Restored",
        afterBadge: "Right · Ground Truth",
        loupeBefore: "Restored",
        loupeAfter: "Ground Truth",
        beforeAlt: `${scene.title}: Restored output`,
        afterAlt: `${scene.title}: Ground truth reference`,
      };
    }
    if (state.pairMode === "noisy-result") {
      return {
        beforeSrc: scene.assets.noisy,
        afterSrc: scene.assets.result,
        beforeBadge: "Before · Noisy Aux",
        afterBadge: "After · Restored",
        loupeBefore: "Before: Noisy Aux",
        loupeAfter: "After: Restored",
        beforeAlt: `${scene.title}: Short-exposure noisy auxiliary`,
        afterAlt: `${scene.title}: Restored output`,
      };
    }
    return {
      beforeSrc: scene.assets.blurred,
      afterSrc: scene.assets.result,
      beforeBadge: "Before · Blurred",
      afterBadge: "After · Restored",
      loupeBefore: "Before: Blurred",
      loupeAfter: "After: Restored",
      beforeAlt: `${scene.title}: Blurred input`,
      afterAlt: `${scene.title}: Restored output`,
    };
  }

  function setSplit(percent) {
    const next = clamp(Math.round(percent * 10) / 10, 0, 100);
    state.split = next;
    stageEl.style.setProperty("--split", `${next}%`);
    const rounded = Math.round(next);
    rangeInput.value = String(rounded);
    splitReadout.textContent = `${rounded}%`;
    const pair = getActivePair(SCENES[state.sceneId]);
    rangeInput.setAttribute(
      "aria-valuetext",
      `${rounded}% ${pair.loupeBefore}, ${100 - rounded}% ${pair.loupeAfter}`,
    );
  }

  function updatePinToggleUi() {
    pinToggleBtn.classList.toggle("is-pinned", state.pinned);
    pinToggleBtn.setAttribute("aria-pressed", String(state.pinned));
    pinToggleBtn.textContent = state.pinned ? "Pinned · Unpin" : "Follow cursor";
  }

  function updateActivePinHighlight() {
    const stageBtns = stagePinsEl.querySelectorAll(".compare-pin");
    const chipBtns = calloutChipsEl.querySelectorAll(".callout-chip");
    stageBtns.forEach((btn, idx) => {
      const active = idx === state.activePinIndex;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    chipBtns.forEach((btn, idx) => {
      const active = idx === state.activePinIndex;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  function updateLoupe() {
    const scene = SCENES[state.sceneId];
    const isOff = state.zoom === 0;
    loupePanesEl.hidden = isOff;
    loupeOffNote.hidden = !isOff;
    reticleEl.hidden = isOff;

    loupeCoordsEl.textContent = `x ${Math.round(state.loupeX)}% · y ${Math.round(state.loupeY)}%`;
    stageEl.style.setProperty("--loupe-x", `${state.loupeX}%`);
    stageEl.style.setProperty("--loupe-y", `${state.loupeY}%`);
    reticleEl.classList.toggle("is-pinned", state.pinned);

    if (isOff) {
      return;
    }

    const stageRect = stageEl.getBoundingClientRect();
    const paneRect = loupeBeforeEl.getBoundingClientRect();
    const bw = paneRect.width || 180;
    const bh = paneRect.height || 180;
    const aspect = scene.height / scene.width;
    const baseW = Math.max(stageRect.width || scene.width, bw);
    const bgW = baseW * state.zoom;
    const bgH = bgW * aspect;

    const fx = state.loupeX / 100;
    const fy = state.loupeY / 100;
    const posX = bw / 2 - fx * bgW;
    const posY = bh / 2 - fy * bgH;

    const sizeVal = `${bgW.toFixed(1)}px ${bgH.toFixed(1)}px`;
    const posVal = `${posX.toFixed(1)}px ${posY.toFixed(1)}px`;

    loupeBeforeEl.style.backgroundSize = sizeVal;
    loupeBeforeEl.style.backgroundPosition = posVal;
    loupeAfterEl.style.backgroundSize = sizeVal;
    loupeAfterEl.style.backgroundPosition = posVal;

    const retW = clamp((bw / bgW) * 100, 4, 100);
    const retH = clamp((bh / bgH) * 100, 4, 100);
    stageEl.style.setProperty("--reticle-w", `${retW.toFixed(2)}%`);
    stageEl.style.setProperty("--reticle-h", `${retH.toFixed(2)}%`);
  }

  function applyPairImages() {
    const scene = SCENES[state.sceneId];
    const pair = getActivePair(scene);

    beforeImg.src = pair.beforeSrc;
    beforeImg.alt = pair.beforeAlt;
    beforeImg.width = scene.width;
    beforeImg.height = scene.height;

    afterImg.src = pair.afterSrc;
    afterImg.alt = pair.afterAlt;
    afterImg.width = scene.width;
    afterImg.height = scene.height;

    beforeBadge.textContent = pair.beforeBadge;
    afterBadge.textContent = pair.afterBadge;

    loupeBeforeEl.style.backgroundImage = `url("${pair.beforeSrc}")`;
    loupeAfterEl.style.backgroundImage = `url("${pair.afterSrc}")`;
    loupeBeforeEl.setAttribute("aria-label", `Magnified ${pair.loupeBefore} region`);
    loupeAfterEl.setAttribute("aria-label", `Magnified ${pair.loupeAfter} region`);
    loupeBeforeLabel.textContent = pair.loupeBefore;
    loupeAfterLabel.textContent = pair.loupeAfter;

    for (const btn of pairButtons) {
      const active = btn.dataset.pairMode === state.pairMode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }

    setSplit(state.split);
    updateLoupe();
  }

  function focusPin(index, { announce = true } = {}) {
    const scene = SCENES[state.sceneId];
    const pin = scene.pins[index];
    if (!pin) {
      return;
    }
    state.activePinIndex = index;
    state.loupeX = pin.x;
    state.loupeY = pin.y;
    state.pinned = true;
    if (state.zoom === 0) {
      setZoom(3);
    }
    setSplit(pin.x);
    updatePinToggleUi();
    updateActivePinHighlight();
    updateLoupe();
    if (announce && liveRegion) {
      liveRegion.textContent = `Pinned detail ${index + 1}: ${pin.label} at x ${pin.x}%, y ${pin.y}%.`;
    }
  }

  function renderPins(scene) {
    stagePinsEl.replaceChildren();
    calloutChipsEl.replaceChildren();

    scene.pins.forEach((pin, idx) => {
      const marker = document.createElement("button");
      marker.type = "button";
      marker.className = "compare-pin";
      marker.style.left = `${pin.x}%`;
      marker.style.top = `${pin.y}%`;
      marker.textContent = String(idx + 1);
      marker.title = `${idx + 1}. ${pin.label}`;
      marker.setAttribute("aria-label", `Inspect detail ${idx + 1}: ${pin.label}`);
      marker.addEventListener("pointerdown", (event) => event.stopPropagation());
      marker.addEventListener("click", (event) => {
        event.stopPropagation();
        focusPin(idx);
      });
      stagePinsEl.append(marker);

      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "callout-chip";
      chip.innerHTML =
        `<span class="callout-num">${idx + 1}</span>` +
        `<span class="callout-text"></span>` +
        `<span class="callout-xy">(${pin.x}%, ${pin.y}%)</span>`;
      chip.querySelector(".callout-text").textContent = pin.label;
      chip.addEventListener("click", () => focusPin(idx));
      calloutChipsEl.append(chip);
    });

    updateActivePinHighlight();
  }

  function renderSceneMeta(scene) {
    sceneTitleEl.textContent = scene.title;
    sceneDimsEl.textContent = `${scene.width} × ${scene.height}`;
    sceneNoteEl.textContent = scene.note;

    sceneMetricsEl.replaceChildren();
    for (const metric of scene.metrics) {
      const wrapper = document.createElement("div");
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = metric.label;
      dd.textContent = metric.value;
      wrapper.append(dt, dd);
      sceneMetricsEl.append(wrapper);
    }
  }

  function setZoom(level) {
    state.zoom = level;
    for (const btn of zoomButtons) {
      const active = Number(btn.dataset.zoom) === level;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    updateLoupe();
  }

  function selectScene(sceneId, { announce = true } = {}) {
    const scene = SCENES[sceneId];
    if (!scene) {
      return;
    }
    state.sceneId = sceneId;
    if (state.pairMode === "result-reference" && !scene.assets.reference) {
      state.pairMode = "blurred-result";
    }
    refPairButton.hidden = !scene.assets.reference;

    for (const tab of sceneTabs) {
      const active = tab.dataset.scene === sceneId;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
    }

    stageEl.style.aspectRatio = `${scene.width} / ${scene.height}`;
    const firstPin = scene.pins[0] || { x: 50, y: 50 };
    state.loupeX = firstPin.x;
    state.loupeY = firstPin.y;
    state.pinned = false;
    state.activePinIndex = 0;
    state.split = 50;

    renderSceneMeta(scene);
    renderPins(scene);
    updatePinToggleUi();
    applyPairImages();

    if (announce && liveRegion) {
      liveRegion.textContent = `Loaded scene ${scene.title} (${scene.width} by ${scene.height}).`;
    }
  }

  function stageCoordsFromEvent(event) {
    const rect = stageEl.getBoundingClientRect();
    const x = clamp(((event.clientX - rect.left) / rect.width) * 100, 0, 100);
    const y = clamp(((event.clientY - rect.top) / rect.height) * 100, 0, 100);
    return { x, y };
  }

  stageEl.addEventListener("pointerdown", (event) => {
    if (event.target.closest(".compare-pin")) {
      return;
    }
    if (event.pointerType === "mouse" && event.button !== 0) {
      return;
    }
    dragging = true;
    dragStartX = event.clientX;
    dragStartY = event.clientY;
    stageEl.classList.add("is-dragging");
    stageEl.setPointerCapture?.(event.pointerId);

    const { x, y } = stageCoordsFromEvent(event);
    setSplit(x);
    if (event.pointerType !== "mouse" && !state.pinned && state.zoom > 0) {
      state.loupeX = x;
      state.loupeY = y;
      state.activePinIndex = -1;
      updateActivePinHighlight();
      updateLoupe();
    }
  });

  stageEl.addEventListener("pointermove", (event) => {
    const { x, y } = stageCoordsFromEvent(event);
    if (dragging) {
      setSplit(x);
      return;
    }
    if (!state.pinned && state.zoom > 0) {
      state.loupeX = x;
      state.loupeY = y;
      if (state.activePinIndex !== -1) {
        state.activePinIndex = -1;
        updateActivePinHighlight();
      }
      updateLoupe();
    }
  });

  function endDrag(event) {
    if (!dragging) {
      return;
    }
    const moved = Math.hypot(event.clientX - dragStartX, event.clientY - dragStartY);
    dragging = false;
    stageEl.classList.remove("is-dragging");
    if (stageEl.hasPointerCapture?.(event.pointerId)) {
      stageEl.releasePointerCapture(event.pointerId);
    }
    if (moved < 5 && state.zoom > 0) {
      const { x, y } = stageCoordsFromEvent(event);
      state.loupeX = x;
      state.loupeY = y;
      state.activePinIndex = -1;
      updateActivePinHighlight();
      updateLoupe();
    }
  }

  stageEl.addEventListener("pointerup", endDrag);
  stageEl.addEventListener("pointercancel", endDrag);

  rangeInput.addEventListener("input", () => {
    setSplit(Number(rangeInput.value));
  });

  rangeInput.addEventListener("keydown", (event) => {
    const step = event.shiftKey ? 10 : 1;
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      setSplit(state.split - step);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      setSplit(state.split + step);
    } else if (event.key === "Home") {
      event.preventDefault();
      setSplit(0);
    } else if (event.key === "End") {
      event.preventDefault();
      setSplit(100);
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
    }
  });

  for (const tab of sceneTabs) {
    tab.addEventListener("click", () => selectScene(tab.dataset.scene));
    tab.addEventListener("keydown", (event) => {
      const idx = sceneTabs.indexOf(tab);
      if (event.key === "ArrowRight") {
        event.preventDefault();
        const next = sceneTabs[(idx + 1) % sceneTabs.length];
        next.focus();
        selectScene(next.dataset.scene);
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        const prev = sceneTabs[(idx - 1 + sceneTabs.length) % sceneTabs.length];
        prev.focus();
        selectScene(prev.dataset.scene);
      }
    });
  }

  for (const btn of pairButtons) {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.pairMode;
      const scene = SCENES[state.sceneId];
      if (mode === "result-reference" && !scene.assets.reference) {
        return;
      }
      state.pairMode = mode;
      applyPairImages();
    });
  }

  for (const btn of zoomButtons) {
    btn.addEventListener("click", () => {
      setZoom(Number(btn.dataset.zoom));
    });
  }

  pinToggleBtn.addEventListener("click", () => {
    state.pinned = !state.pinned;
    updatePinToggleUi();
    updateLoupe();
  });

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => updateLoupe());
    ro.observe(stageEl);
    ro.observe(loupeBeforeEl);
  }
  window.addEventListener("resize", updateLoupe);

  selectScene("05_new1_parking", { announce: false });
}

initCompareWorkbench();
